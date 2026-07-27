//! `POST/GET /api/annotations` and
//! `DELETE /api/annotations/{dataset_id}/{annotation_id}` — thin async HTTP
//! wrappers over `pareto_index::AnnotationStore`, backed by the per-index
//! `pareto_storage::Storage` (one object per annotation, no shared lock).
//!
//! The store requires the index to EXIST — a completed index (its
//! `manifest.json` is present) OR one currently being (re)built (runtime state
//! present) — and 409s otherwise. It deliberately does NOT require
//! `manifest.json` on its own, because overwrite rebuilds delete the manifest
//! first and restore it last, and annotations survive rebuilds (and may
//! reference episodes absent from the current index). Object-store writes need
//! no lock, so there is no "write lock busy" response.

use std::collections::HashMap;

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use futures::future::try_join_all;
use serde::Deserialize;
use pareto_index::{
    AnnotationKey, AnnotationRemoval, AnnotationStore, CURATION_FLAG_ANNOTATION_KEY,
    EpisodeCurationFlag, EpisodeCurationFlagUpdate, current_episode_curation_flags,
};
use utoipa::IntoParams;
use utoipa_axum::router::OpenApiRouter;
use utoipa_axum::routes;

use crate::auth::{Authorized, CurateData, ViewData};
use crate::dto::{
    AnnotationDto, AnnotationsResponse, ApiErrorBody, ClearEpisodeCurationFlagResponse,
    CreateAnnotationRequest, EpisodeCurationFlagDto, EpisodeCurationFlagResponse,
    RemoveAnnotationResponse, SetEpisodeCurationFlagRequest, annotation_dto,
};
use crate::error::ApiError;
use crate::events::{EventBody, RequestActor};
use crate::state::AppState;

pub(crate) fn api_routes() -> OpenApiRouter<AppState> {
    OpenApiRouter::new()
        .routes(routes!(create_annotation, list_annotations))
        .routes(routes!(remove_annotation))
        .routes(routes!(
            set_episode_curation_flag,
            clear_episode_curation_flag
        ))
}

/// Add one annotation to an episode.
///
/// The actor is taken from the `X-Pareto-Actor` header (default `api`).
/// Values must be scalar JSON (string, number, or bool). Emits an
/// `annotation_added` event. Mutating: in gated mode this requires the admin
/// bearer token.
#[utoipa::path(
    post,
    path = "/api/annotations",
    request_body = CreateAnnotationRequest,
    params(
        ("Authorization" = Option<String>, Header,
         description = "Bearer <legacy CLI operator credential>; required for curation in gated mode"),
        ("X-Pareto-Actor" = Option<String>, Header,
         description = "Acting agent/user recorded on the annotation and its event (default \"api\")")
    ),
    responses(
        (status = 201, description = "Annotation added", body = AnnotationDto),
        (status = 400, description = "Malformed key (must be namespace/key) or non-scalar value", body = ApiErrorBody),
        (status = 401, description = "Legacy CLI operator credential required or invalid (gated mode)", body = ApiErrorBody),
        (status = 404, description = "Unknown dataset id", body = ApiErrorBody),
        (status = 409, description = "Dataset has no index directory yet (the store lives in the index directory; a rebuild in progress is fine)", body = ApiErrorBody)
    ),
    tag = "annotations"
)]
pub(crate) async fn create_annotation(
    State(state): State<AppState>,
    authorization: Authorized<CurateData>,
    actor: RequestActor,
    Json(request): Json<CreateAnnotationRequest>,
) -> Result<(StatusCode, Json<AnnotationDto>), ApiError> {
    let scope = authorization.scope();
    let dataset = authorization.scoped_dataset_id(&request.dataset)?;
    let actor = authorization.audit_actor(state.write_access(), &actor);
    // Parse the key at the boundary: downstream code gets the refined type.
    let annotation_key =
        AnnotationKey::parse(&request.key).map_err(ApiError::from_annotation_error)?;
    if annotation_key.as_str() == CURATION_FLAG_ANNOTATION_KEY {
        return Err(ApiError::bad_request(
            "reserved_annotation_key",
            format!(
                "{CURATION_FLAG_ANNOTATION_KEY:?} is reserved; use the typed episode flag endpoint"
            ),
        ));
    }
    let store = open_annotation_store(&state, &dataset).await?;
    let annotation = store
        .add(
            &actor,
            request.episode_index,
            annotation_key,
            request.value,
            request.note,
        )
        .await
        .map_err(ApiError::from_annotation_error)?;

    let annotation_dto = annotation_dto(annotation);
    state.emit_event(
        scope,
        &actor,
        EventBody::AnnotationAdded {
            dataset: request.dataset,
            annotation: annotation_dto.clone(),
        },
    );
    Ok((StatusCode::CREATED, Json(annotation_dto)))
}

/// Set or replace one episode's mutually-exclusive curation flag.
#[utoipa::path(
    put,
    path = "/api/episodes/{dataset_id}/{episode_index}/flag",
    request_body = SetEpisodeCurationFlagRequest,
    params(
        ("dataset_id" = String, Path, description = "Dataset id"),
        ("episode_index" = u32, Path, description = "Episode index"),
        ("Authorization" = Option<String>, Header,
         description = "Bearer <legacy CLI operator credential>; required for curation in gated mode"),
        ("X-Pareto-Actor" = Option<String>, Header,
         description = "Actor recorded on the underlying annotation events (default \"api\")")
    ),
    responses(
        (status = 200, description = "Current episode curation flag", body = EpisodeCurationFlagResponse),
        (status = 401, description = "Legacy CLI operator credential required or invalid (gated mode)", body = ApiErrorBody),
        (status = 404, description = "Unknown dataset id", body = ApiErrorBody),
        (status = 409, description = "Dataset has no index directory yet", body = ApiErrorBody)
    ),
    tag = "annotations"
)]
pub(crate) async fn set_episode_curation_flag(
    State(state): State<AppState>,
    authorization: Authorized<CurateData>,
    actor: RequestActor,
    Path((dataset_id, episode_index)): Path<(String, u32)>,
    Json(request): Json<SetEpisodeCurationFlagRequest>,
) -> Result<Json<EpisodeCurationFlagResponse>, ApiError> {
    let scope = authorization.scope();
    let dataset = authorization.scoped_dataset_id(&dataset_id)?;
    let actor = authorization.audit_actor(state.write_access(), &actor);
    let flag = episode_curation_flag_from_dto(request.flag);
    let store = open_annotation_store(&state, &dataset).await?;
    let update = store
        .set_curation_flag(&actor, episode_index, flag)
        .await
        .map_err(ApiError::from_annotation_error)?;
    state.invalidate_cached_curation_flags(&dataset).await;
    match update {
        EpisodeCurationFlagUpdate::Unchanged(_) => {}
        EpisodeCurationFlagUpdate::Replaced {
            assignment,
            removed_annotation_ids,
        } => {
            for annotation_id in removed_annotation_ids {
                state.emit_event(
                    scope,
                    &actor,
                    EventBody::AnnotationRemoved {
                        dataset: dataset_id.clone(),
                        id: annotation_id,
                    },
                );
            }
            state.emit_event(
                scope,
                &actor,
                EventBody::AnnotationAdded {
                    dataset: dataset_id,
                    annotation: annotation_dto(assignment.annotation),
                },
            );
        }
    }
    Ok(Json(EpisodeCurationFlagResponse { flag: request.flag }))
}

/// Clear any curation flag from one episode. Unknown/already-clear is a
/// successful no-op represented by `removed: false`.
#[utoipa::path(
    delete,
    path = "/api/episodes/{dataset_id}/{episode_index}/flag",
    params(
        ("dataset_id" = String, Path, description = "Dataset id"),
        ("episode_index" = u32, Path, description = "Episode index"),
        ("Authorization" = Option<String>, Header,
         description = "Bearer <legacy CLI operator credential>; required for curation in gated mode"),
        ("X-Pareto-Actor" = Option<String>, Header,
         description = "Actor recorded on underlying annotation events (default \"api\")")
    ),
    responses(
        (status = 200, description = "Clear outcome", body = ClearEpisodeCurationFlagResponse),
        (status = 401, description = "Legacy CLI operator credential required or invalid (gated mode)", body = ApiErrorBody),
        (status = 404, description = "Unknown dataset id", body = ApiErrorBody),
        (status = 409, description = "Dataset has no index directory yet", body = ApiErrorBody)
    ),
    tag = "annotations"
)]
pub(crate) async fn clear_episode_curation_flag(
    State(state): State<AppState>,
    authorization: Authorized<CurateData>,
    actor: RequestActor,
    Path((dataset_id, episode_index)): Path<(String, u32)>,
) -> Result<Json<ClearEpisodeCurationFlagResponse>, ApiError> {
    let scope = authorization.scope();
    let dataset = authorization.scoped_dataset_id(&dataset_id)?;
    let actor = authorization.audit_actor(state.write_access(), &actor);
    let store = open_annotation_store(&state, &dataset).await?;
    let removed_annotation_ids = store
        .clear_curation_flag(episode_index)
        .await
        .map_err(ApiError::from_annotation_error)?;
    state.invalidate_cached_curation_flags(&dataset).await;
    for annotation_id in &removed_annotation_ids {
        state.emit_event(
            scope,
            &actor,
            EventBody::AnnotationRemoved {
                dataset: dataset_id.clone(),
                id: annotation_id.clone(),
            },
        );
    }
    Ok(Json(ClearEpisodeCurationFlagResponse {
        removed: !removed_annotation_ids.is_empty(),
    }))
}

fn episode_curation_flag_from_dto(flag: EpisodeCurationFlagDto) -> EpisodeCurationFlag {
    match flag {
        EpisodeCurationFlagDto::Good => EpisodeCurationFlag::Good,
        EpisodeCurationFlagDto::Bad => EpisodeCurationFlag::Bad,
        EpisodeCurationFlagDto::NeedsReview => EpisodeCurationFlag::NeedsReview,
        EpisodeCurationFlagDto::FlaggedOutlier => EpisodeCurationFlag::FlaggedOutlier,
    }
}

/// Current typed curation flags for one dataset, keyed by episode index.
pub(crate) async fn curation_flags_for_dataset(
    state: &AppState,
    dataset: &pareto_api_types::ScopedDatasetId,
) -> Result<HashMap<u32, EpisodeCurationFlag>, ApiError> {
    if let Some(cached_flags) = state.cached_curation_flags(dataset).await {
        return Ok(cached_flags);
    }
    let store = open_annotation_store(state, dataset).await?;
    let annotations = store
        .list_curation_flag_annotations(None)
        .await
        .map_err(ApiError::from_annotation_error)?;
    let flags_by_episode_index = current_episode_curation_flags(&annotations)
        .into_iter()
        .map(|(episode_index, assignment)| (episode_index, assignment.flag))
        .collect();
    state
        .cache_curation_flags(dataset, &flags_by_episode_index)
        .await;
    Ok(flags_by_episode_index)
}

/// Loads independent per-dataset flag objects concurrently. This keeps broad
/// browse/search scopes from serializing one object-store scan per dataset.
pub(crate) async fn curation_flags_for_datasets(
    state: &AppState,
    scope: &pareto_api_types::DataScope,
    dataset_ids: &[String],
) -> Result<HashMap<String, HashMap<u32, EpisodeCurationFlag>>, ApiError> {
    let flag_maps = try_join_all(dataset_ids.iter().map(|dataset_id| async move {
        let dataset = super::scoped_dataset_id(scope, dataset_id)?;
        Ok::<_, ApiError>((
            dataset_id.clone(),
            curation_flags_for_dataset(state, &dataset).await?,
        ))
    }))
    .await?;
    Ok(flag_maps.into_iter().collect())
}

/// Query parameters of `GET /api/annotations`.
#[derive(Debug, Deserialize, IntoParams)]
pub(crate) struct ListAnnotationsQueryParams {
    /// Dataset id from the catalog.
    dataset: String,
    /// Restrict to one episode.
    episode_index: Option<u32>,
    /// Plain string prefix filter on the key, e.g. `quality/` selects one
    /// namespace.
    key_prefix: Option<String>,
}

/// List live annotations of a dataset, optionally filtered by episode and/or
/// key prefix.
#[utoipa::path(
    get,
    path = "/api/annotations",
    params(ListAnnotationsQueryParams),
    responses(
        (status = 200, description = "Live annotations in chronological order", body = AnnotationsResponse),
        (status = 404, description = "Unknown dataset id", body = ApiErrorBody),
        (status = 409, description = "Dataset has no index directory yet", body = ApiErrorBody)
    ),
    tag = "annotations"
)]
pub(crate) async fn list_annotations(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    Query(params): Query<ListAnnotationsQueryParams>,
) -> Result<Json<AnnotationsResponse>, ApiError> {
    let dataset = authorization.scoped_dataset_id(&params.dataset)?;
    let store = open_annotation_store(&state, &dataset).await?;
    let annotations = store
        .list(params.episode_index, params.key_prefix.as_deref())
        .await
        .map_err(ApiError::from_annotation_error)?;
    Ok(Json(AnnotationsResponse {
        annotations: annotations.into_iter().map(annotation_dto).collect(),
    }))
}

/// Remove one annotation by id.
///
/// Removing an unknown (or already removed) id is a SUCCESS with
/// `removed: false` — an outcome to branch on, not an error. Emits an
/// `annotation_removed` event only when something was actually removed.
/// Mutating: in gated mode this requires the admin bearer token.
#[utoipa::path(
    delete,
    path = "/api/annotations/{dataset_id}/{annotation_id}",
    params(
        ("dataset_id" = String, Path, description = "Dataset id"),
        ("annotation_id" = String, Path, description = "Annotation id from POST/GET /api/annotations"),
        ("Authorization" = Option<String>, Header,
         description = "Bearer <legacy CLI operator credential>; required for curation in gated mode"),
        ("X-Pareto-Actor" = Option<String>, Header,
         description = "Acting agent/user recorded on the removal event (default \"api\")")
    ),
    responses(
        (status = 200, description = "Removal outcome (removed: false when the id was not found)", body = RemoveAnnotationResponse),
        (status = 401, description = "Legacy CLI operator credential required or invalid (gated mode)", body = ApiErrorBody),
        (status = 404, description = "Unknown dataset id", body = ApiErrorBody),
        (status = 409, description = "Dataset has no index directory yet", body = ApiErrorBody)
    ),
    tag = "annotations"
)]
pub(crate) async fn remove_annotation(
    State(state): State<AppState>,
    authorization: Authorized<CurateData>,
    actor: RequestActor,
    Path((dataset_id, annotation_id)): Path<(String, String)>,
) -> Result<Json<RemoveAnnotationResponse>, ApiError> {
    let scope = authorization.scope();
    let dataset = authorization.scoped_dataset_id(&dataset_id)?;
    let actor = authorization.audit_actor(state.write_access(), &actor);
    let store = open_annotation_store(&state, &dataset).await?;
    let removal = store
        .remove(&annotation_id)
        .await
        .map_err(ApiError::from_annotation_error)?;

    let removed = match removal {
        AnnotationRemoval::Removed => {
            state.invalidate_cached_curation_flags(&dataset).await;
            state.emit_event(
                scope,
                &actor,
                EventBody::AnnotationRemoved {
                    dataset: dataset_id,
                    id: annotation_id,
                },
            );
            true
        }
        AnnotationRemoval::NotFound => false,
    };
    Ok(Json(RemoveAnnotationResponse { removed }))
}

/// The single gate every annotation route goes through: 404 for unknown
/// datasets, 409 until the index EXISTS, then the opened
/// [`AnnotationStore`] over the per-index storage.
///
/// "Exists" means either a completed index (its `manifest.json` is present) or
/// one currently being (re)built (runtime state present). The gate deliberately
/// does NOT require `manifest.json` on its own: overwrite rebuilds delete the
/// manifest first and restore it last, and the documented "annotations survive
/// rebuilds" contract means annotating must keep working through that whole
/// window (during which the runtime state is `Indexing`).
async fn open_annotation_store(
    state: &AppState,
    dataset: &pareto_api_types::ScopedDatasetId,
) -> Result<AnnotationStore, ApiError> {
    state.require_dataset(dataset).await?;
    let index_present =
        state.runtime_of(dataset).is_some() || state.manifest_exists(dataset).await?;
    if !index_present {
        return Err(ApiError::conflict(
            "not_indexed",
            "dataset has no index yet; annotations live in the index \
             (POST /api/datasets to index it first)",
        ));
    }
    AnnotationStore::open(state.index_storage(dataset))
        .await
        .map_err(ApiError::from_annotation_error)
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use pareto_embed::MockEmbedder;

    use super::*;

    fn public_dataset(dataset_id: &str) -> pareto_api_types::ScopedDatasetId {
        super::super::scoped_dataset_id(&pareto_api_types::DataScope::Public, dataset_id)
            .expect("valid test dataset id")
    }

    async fn state_with_registered_dataset(data_dir: &Path, dataset_id: &str) -> AppState {
        std::fs::create_dir_all(data_dir).expect("data dir");
        let state = AppState::with_test_defaults(
            data_dir.to_str().expect("utf-8 data dir"),
            Arc::new(MockEmbedder::new()),
        )
        .await
        .expect("open app state");
        let dataset_root = format!("/nonexistent/{dataset_id}");
        let registered_id = state
            .register_dataset_root(
                &pareto_api_types::DataScope::Public,
                Path::new(&dataset_root),
                None,
            )
            .await
            .expect("seed test catalog");
        assert_eq!(registered_id, dataset_id);
        state
    }

    /// Overwrite rebuilds delete `manifest.json` first and restore it last;
    /// annotations only need the index to EXIST (here: the runtime state says
    /// Indexing), so they must keep working through that whole window (the
    /// documented "annotations survive rebuilds" contract).
    #[tokio::test(flavor = "multi_thread")]
    async fn annotations_add_and_list_work_mid_rebuild_when_the_manifest_is_absent() {
        let workspace = tempfile::tempdir().expect("tempdir");
        let state =
            state_with_registered_dataset(&workspace.path().join("data"), "rebuilding").await;
        // Fabricate the rebuild window: the runtime map says Indexing while no
        // manifest.json exists yet.
        let _indexing_handle = state.ensure_indexing_handle(
            &public_dataset("rebuilding"),
            crate::state::IngestExecutionIdentity::for_test_first_attempt("rebuild-job"),
        );
        assert!(
            !state
                .manifest_exists(&public_dataset("rebuilding"))
                .await
                .expect("manifest check"),
            "the rebuild window under test has no manifest.json"
        );

        let annotation_key = AnnotationKey::parse("quality/blur").expect("valid key");
        let store = open_annotation_store(&state, &public_dataset("rebuilding"))
            .await
            .expect("the store must open during the rebuild window");
        let added = store
            .add(
                "mid-rebuild-actor",
                3,
                annotation_key,
                serde_json::json!(0.5),
                None,
            )
            .await
            .expect("adding an annotation must succeed during the rebuild window");

        let listed = open_annotation_store(&state, &public_dataset("rebuilding"))
            .await
            .expect("the store must open during the rebuild window")
            .list(None, None)
            .await
            .expect("listing annotations must succeed during the rebuild window");
        assert_eq!(listed, vec![added]);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn annotations_conflict_only_while_no_index_exists() {
        let workspace = tempfile::tempdir().expect("tempdir");
        let state = state_with_registered_dataset(&workspace.path().join("data"), "bare").await;

        let refusal = open_annotation_store(&state, &public_dataset("bare"))
            .await
            .expect_err("a dataset without an index must be refused");
        assert_eq!(refusal.status, StatusCode::CONFLICT);
        assert_eq!(refusal.body.code, "not_indexed");

        let unknown = open_annotation_store(&state, &public_dataset("nowhere"))
            .await
            .expect_err("an unregistered dataset must be a 404");
        assert_eq!(unknown.status, StatusCode::NOT_FOUND);
        assert_eq!(unknown.body.code, "dataset_not_found");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn curation_mutations_invalidate_the_cached_logical_flag_snapshot() {
        let workspace = tempfile::tempdir().expect("tempdir");
        let state =
            state_with_registered_dataset(&workspace.path().join("data"), "curation-cache").await;
        let _indexing_handle = state.ensure_indexing_handle(
            &public_dataset("curation-cache"),
            crate::state::IngestExecutionIdentity::for_test_first_attempt("curation-job"),
        );

        assert!(
            curation_flags_for_dataset(&state, &public_dataset("curation-cache"))
                .await
                .expect("load initial logical flags")
                .is_empty()
        );

        let _set_flag_response = set_episode_curation_flag(
            State(state.clone()),
            Authorized::<CurateData>::for_test(),
            RequestActor::new("cache-test".to_owned()),
            Path(("curation-cache".to_owned(), 7)),
            Json(SetEpisodeCurationFlagRequest {
                flag: EpisodeCurationFlagDto::NeedsReview,
            }),
        )
        .await
        .expect("set curation flag");
        assert_eq!(
            curation_flags_for_dataset(&state, &public_dataset("curation-cache"))
                .await
                .expect("reload flags after set")
                .get(&7),
            Some(&EpisodeCurationFlag::NeedsReview)
        );

        let _clear_flag_response = clear_episode_curation_flag(
            State(state.clone()),
            Authorized::<CurateData>::for_test(),
            RequestActor::new("cache-test".to_owned()),
            Path(("curation-cache".to_owned(), 7)),
        )
        .await
        .expect("clear curation flag");
        assert!(
            curation_flags_for_dataset(&state, &public_dataset("curation-cache"))
                .await
                .expect("reload flags after clear")
                .is_empty()
        );
    }
}
