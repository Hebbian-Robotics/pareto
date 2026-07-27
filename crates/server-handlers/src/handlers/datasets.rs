//! `GET/POST /api/datasets` and `GET/DELETE /api/datasets/{id}`.

use std::collections::BTreeSet;
use std::path::PathBuf;

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use futures::{StreamExt, TryStreamExt, stream};
use serde::Deserialize;
use pareto_index::IndexManifest;
use pareto_jobs::{DatasetRecord, DatasetTag};
use pareto_lerobot::Dataset;
use utoipa::IntoParams;
use utoipa_axum::router::OpenApiRouter;
use utoipa_axum::routes;

use crate::auth::{Authorized, CurateData, ManageDatasets, ViewData};
use crate::dto::{
    ApiErrorBody, AttachDatasetRequest, AttachDatasetResponse, DatasetDetail,
    DatasetDetailLifecycle, DatasetIndexSummary, DatasetStatus, DatasetSummary,
    DatasetSummaryLifecycle, DatasetsResponse, RegisterDatasetRequest, RegisterDatasetResponse,
    ReindexDatasetRequest, UpdateDatasetTagsRequest, dataset_detail_from_lifecycle,
    dataset_summary_from_lifecycle, index_progress_dto,
};
use crate::error::ApiError;
use crate::events::{EventBody, PUBLIC_INDEXING_FAILURE_MESSAGE, RequestActor};
use crate::registration::parse_registration;
use crate::state::{AppState, DatasetAttachmentOutcome, DerivedDatasetStatus};

pub(crate) fn api_routes() -> OpenApiRouter<AppState> {
    OpenApiRouter::new()
        .routes(routes!(list_datasets, register_dataset))
        .routes(routes!(attach_dataset))
        .routes(routes!(
            get_dataset_detail,
            update_dataset_tags,
            delete_dataset
        ))
        .routes(routes!(reindex_dataset))
}

const MAX_DATASET_TAGS: usize = 32;
const DATASET_STATUS_READ_CONCURRENCY: usize = 8;

#[derive(Debug, Deserialize, IntoParams)]
pub(crate) struct ListDatasetsQueryParams {
    /// Restrict the listing to datasets carrying this exact normalized tag.
    tag: Option<String>,
}

/// List registered datasets with their index status.
#[utoipa::path(
    get,
    path = "/api/datasets",
    params(ListDatasetsQueryParams),
    responses(
        (status = 200, description = "All registered datasets", body = DatasetsResponse)
    ),
    tag = "datasets"
)]
pub(crate) async fn list_datasets(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    Query(query_params): Query<ListDatasetsQueryParams>,
) -> Result<Json<DatasetsResponse>, ApiError> {
    let tag_filter = query_params
        .tag
        .as_deref()
        .map(DatasetTag::parse)
        .transpose()
        .map_err(|error| ApiError::bad_request("invalid_dataset_tag", error.to_string()))?;
    let matching_dataset_records: Vec<DatasetRecord> = state
        .dataset_records(authorization.scope())
        .await?
        .into_iter()
        .filter(|record| {
            tag_filter
                .as_ref()
                .is_none_or(|tag| record.tags.contains(tag))
        })
        .collect();
    // Preserve catalog order while overlapping the small remote manifest and
    // job-store reads that determine each dataset's status.
    let datasets = stream::iter(matching_dataset_records)
        .map(|record| {
            let state = state.clone();
            let scope = authorization.scope().clone();
            async move {
                let dataset = super::scoped_dataset_id(&scope, &record.id)?;
                let derived_status = state.derive_dataset_status(&dataset).await;
                Ok::<_, ApiError>(summarize_dataset(&record, derived_status))
            }
        })
        .buffered(DATASET_STATUS_READ_CONCURRENCY)
        .try_collect()
        .await?;
    Ok(Json(DatasetsResponse { datasets }))
}

/// Replace a dataset's small curation-tag set. Tags are normalized to
/// lowercase, de-duplicated, and sorted by the typed catalog representation.
#[utoipa::path(
    put,
    path = "/api/datasets/{id}/tags",
    request_body = UpdateDatasetTagsRequest,
    params(
        ("id" = String, Path, description = "Dataset id"),
        ("Authorization" = Option<String>, Header,
         description = "Bearer <legacy CLI operator credential>; required for curation in gated mode")
    ),
    responses(
        (status = 200, description = "Updated dataset summary", body = DatasetSummary),
        (status = 400, description = "Too many or malformed tags", body = ApiErrorBody),
        (status = 401, description = "Legacy CLI operator credential required or invalid (gated mode)", body = ApiErrorBody),
        (status = 404, description = "Unknown dataset id", body = ApiErrorBody)
    ),
    tag = "datasets"
)]
pub(crate) async fn update_dataset_tags(
    State(state): State<AppState>,
    authorization: Authorized<CurateData>,
    Path(dataset_id): Path<String>,
    Json(request): Json<UpdateDatasetTagsRequest>,
) -> Result<Json<DatasetSummary>, ApiError> {
    if request.tags.len() > MAX_DATASET_TAGS {
        return Err(ApiError::bad_request(
            "too_many_dataset_tags",
            format!("a dataset may have at most {MAX_DATASET_TAGS} tags"),
        ));
    }
    let tags = request
        .tags
        .iter()
        .map(|raw_tag| {
            DatasetTag::parse(raw_tag)
                .map_err(|error| ApiError::bad_request("invalid_dataset_tag", error.to_string()))
        })
        .collect::<Result<BTreeSet<_>, _>>()?;
    let dataset = authorization.scoped_dataset_id(&dataset_id)?;
    let updated_record = state.replace_dataset_tags(&dataset, tags).await?;
    let derived_status = state.derive_dataset_status(&dataset).await;
    Ok(Json(summarize_dataset(&updated_record, derived_status)))
}

/// Remove a dataset's catalog registration.
///
/// Deregisters the id ONLY: index builds, raw data, and converted artifacts
/// on storage are untouched, so a dataset with a surviving complete index can
/// be re-adopted later via `POST /api/datasets/attach`. Refused while an
/// ingest job is queued or running. Mutating: in gated mode this requires the
/// admin bearer token.
#[utoipa::path(
    delete,
    path = "/api/datasets/{id}",
    params(
        ("id" = String, Path, description = "Dataset id"),
        ("Authorization" = Option<String>, Header,
         description = "Bearer <legacy CLI operator credential>; required for dataset management in gated mode")
    ),
    responses(
        (status = 204, description = "Dataset registration removed"),
        (status = 401, description = "Legacy CLI operator credential required or invalid (gated mode)", body = ApiErrorBody),
        (status = 404, description = "Unknown dataset id", body = ApiErrorBody),
        (status = 409, description = "An ingest job is queued or running for this dataset", body = ApiErrorBody)
    ),
    tag = "datasets"
)]
pub(crate) async fn delete_dataset(
    State(state): State<AppState>,
    authorization: Authorized<ManageDatasets>,
    Path(dataset_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let dataset = authorization.scoped_dataset_id(&dataset_id)?;
    state.delete_dataset(&dataset).await?;
    Ok(StatusCode::NO_CONTENT)
}

/// Register a dataset and start indexing it in the background.
///
/// Re-registering the same dataset path reuses its id; re-indexing an
/// already-indexed dataset requires `overwrite=true`. Progress can be
/// observed via `GET /api/datasets/{id}/progress`. Mutating: in gated mode
/// this requires the admin bearer token.
#[utoipa::path(
    post,
    path = "/api/datasets",
    request_body = RegisterDatasetRequest,
    params(
        ("Authorization" = Option<String>, Header,
         description = "Bearer <legacy CLI operator credential>; required for dataset management in gated mode"),
        ("X-Pareto-Actor" = Option<String>, Header,
         description = "Acting agent/user recorded on the registration/indexing events (default \"api\")")
    ),
    responses(
        (status = 202, description = "Dataset registered; indexing started", body = RegisterDatasetResponse),
        (status = 400, description = "Not a readable LeRobot v3 dataset, or invalid options", body = ApiErrorBody),
        (status = 401, description = "Legacy CLI operator credential required or invalid (gated mode)", body = ApiErrorBody),
        (status = 409, description = "Already indexing, or already indexed without overwrite=true", body = ApiErrorBody)
    ),
    tag = "datasets"
)]
pub(crate) async fn register_dataset(
    State(state): State<AppState>,
    authorization: Authorized<ManageDatasets>,
    actor: RequestActor,
    Json(request): Json<RegisterDatasetRequest>,
) -> Result<(StatusCode, Json<RegisterDatasetResponse>), ApiError> {
    let scope = authorization.scope().clone();
    let actor = authorization.audit_actor(state.write_access(), &actor);
    // `request.path` may be a local path or an object-store URI (gs://…); it is
    // parsed into a DatasetSource at this boundary.
    let dataset_path = PathBuf::from(&request.path);
    let dataset = crate::open_registered_dataset(&dataset_path)
        .await
        .map_err(|open_error| ApiError::bad_request("invalid_dataset", open_error.to_string()))?;
    // Validate NOW so an invalid request is a 400 before anything mutates; the
    // executor re-parses the same request at its own boundary (it may run in
    // another process).
    let registration = parse_registration(&dataset, request.clone())?;

    // Everything that mutates state (catalog entry, the Indexing mark, and
    // the job creation/dispatch) runs inside ONE spawned task: a client
    // disconnect drops this handler future mid-await, but the spawned task
    // always runs to completion, so the runtime map can never be left stuck
    // in Indexing without an executor attached.
    let (dataset_id, job_id) = tokio::spawn(register_and_start_index_build(
        state,
        scope,
        dataset,
        request,
        registration.overwrite_requested,
        actor,
    ))
    .await
    .map_err(ApiError::from_join_error)??;

    Ok((
        StatusCode::ACCEPTED,
        Json(RegisterDatasetResponse {
            id: dataset_id,
            job_id,
            status: DatasetStatus::Indexing,
        }),
    ))
}

/// Attach an already-built index to the catalog WITHOUT starting a build.
///
/// This is the catalog-only foundation: it registers the dataset root (reusing
/// its id when the root is already registered) and requires that a complete
/// index ALREADY exists for it — the opposite of [`register_dataset`], which
/// starts an ingest. Use it to adopt an index that was built elsewhere (e.g.
/// copied onto a fresh server's data root) without re-ingesting. Mutating: in
/// gated mode this requires the admin bearer token.
#[utoipa::path(
    post,
    path = "/api/datasets/attach",
    request_body = AttachDatasetRequest,
    params(
        ("Authorization" = Option<String>, Header,
         description = "Bearer <legacy CLI operator credential>; required for dataset management in gated mode"),
        ("X-Pareto-Actor" = Option<String>, Header,
         description = "Acting agent/user recorded on the registration event (default \"api\")")
    ),
    responses(
        (status = 201, description = "Dataset attached; a complete index already exists", body = AttachDatasetResponse),
        (status = 400, description = "Not a readable LeRobot v3 dataset", body = ApiErrorBody),
        (status = 401, description = "Legacy CLI operator credential required or invalid (gated mode)", body = ApiErrorBody),
        (status = 409, description = "No built index exists to attach", body = ApiErrorBody)
    ),
    tag = "datasets"
)]
pub(crate) async fn attach_dataset(
    State(state): State<AppState>,
    authorization: Authorized<ManageDatasets>,
    actor: RequestActor,
    Json(request): Json<AttachDatasetRequest>,
) -> Result<(StatusCode, Json<AttachDatasetResponse>), ApiError> {
    let scope = authorization.scope();
    let actor = authorization.audit_actor(state.write_access(), &actor);
    // Same boundary parse as `register_dataset`: the path may be a local path
    // or an object-store URI. Opening it yields the canonical root identity, so
    // the id an attach allocates matches the id a register+build would.
    let dataset_path = PathBuf::from(&request.path);
    let dataset = crate::open_registered_dataset(&dataset_path)
        .await
        .map_err(|open_error| ApiError::bad_request("invalid_dataset", open_error.to_string()))?;
    let dataset_root = dataset.root_identifier();
    let dataset_id = match state.attach_dataset_root(scope, &dataset_root).await? {
        DatasetAttachmentOutcome::Attached { dataset_id } => dataset_id,
        DatasetAttachmentOutcome::IndexMissing { dataset_id } => {
            return Err(ApiError::conflict(
                "index_missing",
                format!(
                    "dataset {dataset_id:?} has no built index to attach; \
                 register it with POST /api/datasets to build one"
                ),
            ));
        }
    };
    state.emit_event(
        scope,
        &actor,
        EventBody::DatasetRegistered {
            id: dataset_id.clone(),
        },
    );

    Ok((
        StatusCode::CREATED,
        Json(AttachDatasetResponse {
            id: dataset_id,
            status: DatasetStatus::Indexed,
        }),
    ))
}

/// Uninterruptible tail of [`register_dataset`], run via `tokio::spawn`:
/// registers the dataset root and creates + dispatches the durable ingest job,
/// regardless of whether the requesting client is still connected. The
/// queued job record itself makes the dataset report `Indexing` before a
/// worker claims it. Returns `(dataset_id, job_id)`.
async fn register_and_start_index_build(
    state: AppState,
    scope: pareto_api_types::DataScope,
    dataset: Dataset,
    request: RegisterDatasetRequest,
    overwrite_requested: bool,
    actor: String,
) -> Result<(String, String), ApiError> {
    // Register the stable identity (canonical local path, or gs://… URI), never
    // the object-store source's temp materialization cache.
    let dataset_root = dataset.root_identifier();
    let dataset_id = state
        .register_dataset_root(&scope, &dataset_root, request.name.as_deref())
        .await?;
    state.emit_event(
        &scope,
        &actor,
        EventBody::DatasetRegistered {
            id: dataset_id.clone(),
        },
    );

    // The job spec is the ALREADY-VALIDATED request with its path pinned to
    // the canonical registered root.
    let mut canonical_request = request;
    canonical_request.path = dataset_root.to_string_lossy().into_owned();
    let job_spec = serde_json::to_value(&canonical_request).map_err(|serialize_error| {
        ApiError::internal(format!(
            "cannot serialize the ingest job spec: {serialize_error}"
        ))
    })?;
    // Admission STARTS the job — acceptance and delivery are one atomic
    // control-plane operation.
    let job_id = state
        .admit_ingest_job(
            super::scoped_dataset_id(&scope, &dataset_id)?,
            overwrite_requested,
            job_spec,
            actor.clone(),
        )
        .await?;
    state.emit_event(
        &scope,
        &actor,
        EventBody::DatasetIndexStarted {
            id: dataset_id.clone(),
        },
    );

    // Any cached open index points at data the rebuild will replace.
    state
        .invalidate_index_cache(&super::scoped_dataset_id(&scope, &dataset_id)?)
        .await;

    Ok((dataset_id, job_id))
}

/// Re-run the ingest/index build for an ALREADY-REGISTERED dataset by id.
///
/// The server resolves the source root from the catalog, so re-ingesting does
/// not require repeating the raw path. It reuses the exact build-start
/// machinery of [`register_dataset`]; an omitted `overwrite` defaults to `true`
/// because rebuilding an indexed dataset is the intent. Progress is observable
/// via `GET /api/datasets/{id}/progress`. Mutating: in gated mode this requires
/// the admin bearer token.
#[utoipa::path(
    post,
    path = "/api/datasets/{id}/reindex",
    request_body = ReindexDatasetRequest,
    params(
        ("id" = String, Path, description = "Dataset id"),
        ("Authorization" = Option<String>, Header,
         description = "Bearer <legacy CLI operator credential>; required for dataset management in gated mode"),
        ("X-Pareto-Actor" = Option<String>, Header,
         description = "Acting agent/user recorded on the indexing events (default \"api\")")
    ),
    responses(
        (status = 202, description = "Re-index started", body = RegisterDatasetResponse),
        (status = 400, description = "The registered dataset root is no longer a readable LeRobot v3 dataset, or invalid options", body = ApiErrorBody),
        (status = 401, description = "Legacy CLI operator credential required or invalid (gated mode)", body = ApiErrorBody),
        (status = 404, description = "Unknown dataset id", body = ApiErrorBody),
        (status = 409, description = "Already indexing, or already indexed with overwrite=false", body = ApiErrorBody)
    ),
    tag = "datasets"
)]
pub(crate) async fn reindex_dataset(
    State(state): State<AppState>,
    authorization: Authorized<ManageDatasets>,
    actor: RequestActor,
    Path(dataset_id): Path<String>,
    Json(request): Json<ReindexDatasetRequest>,
) -> Result<(StatusCode, Json<RegisterDatasetResponse>), ApiError> {
    let scope = authorization.scope().clone();
    let scoped_dataset = authorization.scoped_dataset_id(&dataset_id)?;
    let actor = authorization.audit_actor(state.write_access(), &actor);
    // The id must already be registered; its stored root is the source of the
    // rebuild (the caller never repeats the raw path).
    let dataset_record = state.require_dataset(&scoped_dataset).await?;
    let dataset_root = PathBuf::from(&dataset_record.dataset_root);
    let dataset = crate::open_registered_dataset(&dataset_root)
        .await
        .map_err(|open_error| {
            ApiError::bad_request(
                "dataset_root_unreadable",
                format!(
                    "the registered root of dataset {dataset_id:?} can no longer be opened: \
                     {open_error}"
                ),
            )
        })?;
    // Reuse the register+build path: pin the request to the stored root and
    // default an omitted overwrite to a rebuild, then validate before mutating.
    let register_request = request.into_register_request(dataset_record.dataset_root);
    let registration = parse_registration(&dataset, register_request.clone())?;

    let (rebuilt_dataset_id, job_id) = tokio::spawn(register_and_start_index_build(
        state,
        scope,
        dataset,
        register_request,
        registration.overwrite_requested,
        actor,
    ))
    .await
    .map_err(ApiError::from_join_error)??;

    Ok((
        StatusCode::ACCEPTED,
        Json(RegisterDatasetResponse {
            id: rebuilt_dataset_id,
            job_id,
            status: DatasetStatus::Indexing,
        }),
    ))
}

/// Dataset detail: summary, live progress or failure, and dataset metadata.
#[utoipa::path(
    get,
    path = "/api/datasets/{id}",
    params(("id" = String, Path, description = "Dataset id")),
    responses(
        (status = 200, description = "Dataset detail", body = DatasetDetail),
        (status = 404, description = "Unknown dataset id", body = ApiErrorBody)
    ),
    tag = "datasets"
)]
pub(crate) async fn get_dataset_detail(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    Path(dataset_id): Path<String>,
) -> Result<Json<DatasetDetail>, ApiError> {
    let dataset = authorization.scoped_dataset_id(&dataset_id)?;
    let record = state.require_dataset(&dataset).await?;
    let derived_status = state.derive_dataset_status(&dataset).await;
    let presentation = DatasetPresentation::new(&record, derived_status);
    let dataset_root = PathBuf::from(&record.dataset_root);
    let metadata = read_dataset_metadata(&dataset_root).await;
    Ok(Json(presentation.into_detail(metadata)))
}

struct DatasetPresentation {
    id: String,
    tags: Vec<String>,
    lifecycle: DatasetDetailLifecycle,
}

impl DatasetPresentation {
    fn new(record: &DatasetRecord, derived_status: DerivedDatasetStatus) -> Self {
        let lifecycle = match derived_status {
            DerivedDatasetStatus::Unindexed => DatasetDetailLifecycle::Unindexed,
            DerivedDatasetStatus::Indexing {
                snapshot,
                servable_manifest,
            } => DatasetDetailLifecycle::Indexing {
                index: servable_manifest.map(index_summary_from_manifest),
                progress: snapshot.as_ref().map(index_progress_dto),
            },
            DerivedDatasetStatus::Indexed { manifest } => DatasetDetailLifecycle::Indexed {
                index: index_summary_from_manifest(manifest),
            },
            DerivedDatasetStatus::Failed { error: _ } => DatasetDetailLifecycle::Failed {
                error: PUBLIC_INDEXING_FAILURE_MESSAGE.to_owned(),
            },
        };
        Self {
            id: record.id.clone(),
            tags: record
                .tags
                .iter()
                .map(|tag| tag.as_str().to_owned())
                .collect(),
            lifecycle,
        }
    }

    fn into_summary(self) -> DatasetSummary {
        let lifecycle = match self.lifecycle {
            DatasetDetailLifecycle::Unindexed => DatasetSummaryLifecycle::Unindexed,
            DatasetDetailLifecycle::Indexing { index, .. } => {
                DatasetSummaryLifecycle::Indexing { index }
            }
            DatasetDetailLifecycle::Indexed { index } => DatasetSummaryLifecycle::Indexed { index },
            DatasetDetailLifecycle::Failed { .. } => DatasetSummaryLifecycle::Failed,
        };
        dataset_summary_from_lifecycle(self.id, self.tags, lifecycle)
    }

    fn into_detail(self, metadata: DatasetRootMetadata) -> DatasetDetail {
        dataset_detail_from_lifecycle(
            self.id,
            self.tags,
            self.lifecycle,
            metadata.episode_count,
            metadata.episode_indices,
            metadata.tasks,
        )
    }
}

/// Builds the summary DTO from one exhaustively modeled derived status.
pub(crate) fn summarize_dataset(
    record: &DatasetRecord,
    derived_status: DerivedDatasetStatus,
) -> DatasetSummary {
    let presentation = DatasetPresentation::new(record, derived_status);
    presentation.into_summary()
}

fn index_summary_from_manifest(manifest: IndexManifest) -> DatasetIndexSummary {
    DatasetIndexSummary {
        total_episodes: manifest.total_episodes,
        target_total_episodes: manifest.target_total_episodes(),
        total_frames_indexed: manifest.total_frames_indexed,
        cameras_indexed: manifest.cameras_indexed,
        embedding_model_id: manifest.embedding_model_id,
        sample_fps: manifest.sample_fps,
    }
}

/// Detail fields read from the dataset metadata; every field is `None` when
/// the dataset root cannot be opened anymore.
struct DatasetRootMetadata {
    episode_count: Option<u32>,
    /// REAL episode indices in dataset order (possibly non-contiguous).
    episode_indices: Option<Vec<u32>>,
    tasks: Option<Vec<String>>,
}

/// Episode count, real episode indices, and unique task list from the
/// dataset metadata; all-`None` (with a warning) when the dataset root
/// cannot be opened anymore.
async fn read_dataset_metadata(dataset_root: &std::path::Path) -> DatasetRootMetadata {
    match crate::open_registered_dataset(dataset_root).await {
        Ok(dataset) => {
            let unique_tasks: BTreeSet<String> = dataset
                .episodes()
                .iter()
                .flat_map(|episode| episode.tasks.iter().cloned())
                .collect();
            let episode_indices: Vec<u32> = dataset
                .episodes()
                .iter()
                .map(|episode| episode.episode_index)
                .collect();
            DatasetRootMetadata {
                episode_count: Some(dataset.info().total_episodes),
                episode_indices: Some(episode_indices),
                tasks: Some(unique_tasks.into_iter().collect()),
            }
        }
        Err(open_error) => {
            tracing::warn!(
                dataset_root = %dataset_root.display(),
                error = %open_error,
                "registered dataset root is unreadable"
            );
            DatasetRootMetadata {
                episode_count: None,
                episode_indices: None,
                tasks: None,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path as FilePath;
    use std::sync::Arc;
    use std::task::Poll;
    use std::time::Duration;

    use crate::dto::EpisodeSampleStrategyDto;

    use arrow_array::builder::{ListBuilder, StringBuilder};
    use arrow_array::{ArrayRef, Int64Array, RecordBatch};
    use parquet::arrow::ArrowWriter;
    use pareto_embed::MockEmbedder;

    use super::*;
    use crate::state::DatasetRuntime;

    fn public_dataset(dataset_id: &str) -> pareto_api_types::ScopedDatasetId {
        super::super::scoped_dataset_id(&pareto_api_types::DataScope::Public, dataset_id)
            .expect("valid test dataset id")
    }

    #[test]
    fn indexing_summary_includes_browsable_checkpoint_counts() {
        let dataset_record = DatasetRecord {
            scope: pareto_api_types::DataScope::Public,
            id: "folding".to_owned(),
            dataset_root: "/datasets/folding".to_owned(),
            created_at_unix_secs: 1,
            tags: BTreeSet::default(),
        };
        let checkpoint_manifest = IndexManifest {
            version: pareto_index::SUPPORTED_MANIFEST_VERSION,
            dataset_root: std::path::PathBuf::from("/datasets/folding"),
            embedding_model_id: "mock/deterministic-v1".to_owned(),
            embedding_dimension: 32,
            sample_fps: 1.0,
            frame_max_dim: 512,
            preview_height: 480,
            cameras_indexed: vec!["observation.images.front".to_owned()],
            total_episodes: 27,
            total_frames_indexed: 540,
            created_at_unix_secs: 2,
            publication_state: pareto_index::IndexPublicationState::Checkpoint {
                target_total_episodes: 130,
            },
        };

        let summary = summarize_dataset(
            &dataset_record,
            DerivedDatasetStatus::Indexing {
                snapshot: None,
                servable_manifest: Some(checkpoint_manifest),
            },
        );

        let serialized_summary = serde_json::to_value(&summary).expect("serialize summary");
        assert_eq!(serialized_summary["status"], "indexing");
        assert_eq!(serialized_summary["total_episodes"], 27);
        assert_eq!(serialized_summary["target_total_episodes"], 130);
        assert_eq!(serialized_summary["total_frames_indexed"], 540);
        assert_eq!(
            serialized_summary["embedding_model_id"],
            "mock/deterministic-v1"
        );
    }

    #[test]
    fn failed_dataset_summary_does_not_expose_the_executor_error() {
        let dataset_record = DatasetRecord {
            scope: pareto_api_types::DataScope::Public,
            id: "folding".to_owned(),
            dataset_root: "/internal/datasets/folding".to_owned(),
            created_at_unix_secs: 1,
            tags: BTreeSet::default(),
        };

        let presentation = DatasetPresentation::new(
            &dataset_record,
            DerivedDatasetStatus::Failed {
                error: "failed to open /internal/datasets/folding/meta/info.json".to_owned(),
            },
        );

        let DatasetDetailLifecycle::Failed {
            error: public_error,
        } = presentation.lifecycle
        else {
            panic!("a failed dataset must carry only its public failure message");
        };
        assert_eq!(public_error, PUBLIC_INDEXING_FAILURE_MESSAGE);
    }

    /// Writes the smallest dataset `Dataset::open` accepts — the given
    /// episodes (indices may be NON-CONTIGUOUS, e.g. an exported subset), no
    /// video features. Indexing it fails fast ("no video features to
    /// index"), which is exactly what the cancellation test needs — a build
    /// task that terminates without ffmpeg or network access.
    fn write_camera_free_dataset_with_episodes(dataset_root: &FilePath, episode_indices: &[i64]) {
        const FRAMES_PER_EPISODE: i64 = 5;
        let meta_dir = dataset_root.join("meta");
        let episodes_chunk_dir = meta_dir.join("episodes").join("chunk-000");
        std::fs::create_dir_all(&episodes_chunk_dir).unwrap();
        let episode_count = i64::try_from(episode_indices.len()).unwrap();
        std::fs::write(
            meta_dir.join("info.json"),
            serde_json::json!({
                "codebase_version": "v3.0",
                "robot_type": "test-arm",
                "total_episodes": episode_count,
                "total_frames": episode_count * FRAMES_PER_EPISODE,
                "fps": 30.0,
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                "features": {}
            })
            .to_string(),
        )
        .unwrap();

        let mut tasks_builder = ListBuilder::new(StringBuilder::new());
        for _ in episode_indices {
            tasks_builder.values().append_value("pick the brick");
            tasks_builder.append(true);
        }
        let int64_column = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
        let dataset_from_indices: Vec<i64> = (0..episode_count)
            .map(|position| position * FRAMES_PER_EPISODE)
            .collect();
        let dataset_to_indices: Vec<i64> = (0..episode_count)
            .map(|position| (position + 1) * FRAMES_PER_EPISODE)
            .collect();
        let batch = RecordBatch::try_from_iter(vec![
            ("episode_index", int64_column(episode_indices.to_vec())),
            (
                "length",
                int64_column(vec![FRAMES_PER_EPISODE; episode_indices.len()]),
            ),
            ("tasks", Arc::new(tasks_builder.finish()) as ArrayRef),
            ("dataset_from_index", int64_column(dataset_from_indices)),
            ("dataset_to_index", int64_column(dataset_to_indices)),
            (
                "data/chunk_index",
                int64_column(vec![0; episode_indices.len()]),
            ),
            (
                "data/file_index",
                int64_column(vec![0; episode_indices.len()]),
            ),
        ])
        .unwrap();
        let parquet_file =
            std::fs::File::create(episodes_chunk_dir.join("file-000.parquet")).unwrap();
        let mut parquet_writer = ArrowWriter::try_new(parquet_file, batch.schema(), None).unwrap();
        parquet_writer.write(&batch).unwrap();
        parquet_writer.close().unwrap();
    }

    fn write_minimal_camera_free_dataset(dataset_root: &FilePath) {
        write_camera_free_dataset_with_episodes(dataset_root, &[0]);
    }

    /// Simulates a client disconnect at the worst moment: the handler future
    /// is dropped right after the runtime map was flipped to Indexing but
    /// before the handler was polled again. The mark-and-enqueue critical
    /// section runs in its own spawned task, so the ingest job must still be
    /// durably created and handed to the queue — the dataset is never left
    /// marked Indexing with no job behind it for a worker to run.
    #[tokio::test(flavor = "multi_thread")]
    async fn dropping_the_register_handler_mid_flight_cannot_strand_the_indexing_state() {
        let workspace = tempfile::tempdir().unwrap();
        let dataset_root = workspace.path().join("tiny_set");
        write_minimal_camera_free_dataset(&dataset_root);
        let state = AppState::with_test_defaults(
            workspace
                .path()
                .join("data")
                .to_str()
                .expect("utf-8 data dir"),
            Arc::new(MockEmbedder::new()),
        )
        .await
        .expect("open app state");

        let request = RegisterDatasetRequest {
            path: dataset_root.to_string_lossy().into_owned(),
            name: None,
            sample_fps: None,
            frame_max_dim: None,
            preview_heights: None,
            preview_crf: None,
            cameras: None,
            episodes: None,
            max_episodes: None,
            sample: None,
            max_episodes_per_task: None,
            embed_concurrency: None,
            media_concurrency: None,
            overwrite: None,
        };
        let mut handler_future = Box::pin(register_dataset(
            State(state.clone()),
            Authorized::<ManageDatasets>::for_test(),
            RequestActor::new("api".to_owned()),
            Json(request),
        ));

        // Drive the handler only until the Indexing mark first becomes
        // visible, then stop polling. (If the handler completes before we
        // observe the mark, the spawn already happened — also safe.)
        let mark_deadline = tokio::time::Instant::now() + Duration::from_mins(1);
        loop {
            if matches!(
                state.runtime_of(&public_dataset("tiny-set")),
                Some(DatasetRuntime::Indexing(_))
            ) {
                break;
            }
            if let Poll::Ready(handler_result) = futures::poll!(handler_future.as_mut()) {
                let (status_code, response) = handler_result.expect("register_dataset succeeds");
                assert_eq!(status_code, StatusCode::ACCEPTED);
                assert_eq!(response.id, "tiny-set");
                break;
            }
            assert!(
                tokio::time::Instant::now() < mark_deadline,
                "the handler never marked the dataset as Indexing"
            );
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        drop(handler_future);

        // The spawned critical section must still complete after the client
        // disconnect: a durable ingest job exists and is Queued for a worker.
        // Before the mark-and-enqueue was made drop-safe this timed out with the
        // runtime marked Indexing but no job ever enqueued.
        let enqueue_deadline = tokio::time::Instant::now() + Duration::from_mins(1);
        loop {
            if let Some(ingest_job) = state
                .latest_ingest_job(&public_dataset("tiny-set"))
                .await
                .expect("ingest job lookup")
            {
                assert_eq!(
                    ingest_job.status(),
                    pareto_jobs::JobStatus::Queued,
                    "the ingest job must be awaiting a worker, not executed in-process"
                );
                break;
            }
            assert!(
                tokio::time::Instant::now() < enqueue_deadline,
                "the dropped register handler never enqueued a durable ingest job"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    /// Attach refuses (409) a dataset that has no built index without mutating
    /// the catalog or creating an ingest job.
    #[tokio::test(flavor = "multi_thread")]
    async fn attach_without_an_index_leaves_the_catalog_unchanged() {
        let workspace = tempfile::tempdir().unwrap();
        let dataset_root = workspace.path().join("tiny_set");
        write_minimal_camera_free_dataset(&dataset_root);
        let state = AppState::with_test_defaults(
            workspace
                .path()
                .join("data")
                .to_str()
                .expect("utf-8 data dir"),
            Arc::new(MockEmbedder::new()),
        )
        .await
        .expect("open app state");

        let refusal = attach_dataset(
            State(state.clone()),
            Authorized::<ManageDatasets>::for_test(),
            RequestActor::new("api".to_owned()),
            Json(AttachDatasetRequest {
                path: dataset_root.to_string_lossy().into_owned(),
            }),
        )
        .await
        .expect_err("attach without a built index must fail");
        assert_eq!(refusal.status, StatusCode::CONFLICT);
        assert_eq!(refusal.body.code, "index_missing");

        assert!(
            state
                .dataset_record(&public_dataset("tiny-set"))
                .await
                .expect("catalog lookup")
                .is_none(),
            "a rejected attach must leave the catalog unchanged"
        );
        assert!(
            state
                .latest_ingest_job(&public_dataset("tiny-set"))
                .await
                .expect("ingest job lookup")
                .is_none(),
            "attach must not create an ingest job"
        );
    }

    /// Attaching an unreadable path is a 400 before anything touches the
    /// catalog, mirroring the register boundary.
    #[tokio::test(flavor = "multi_thread")]
    async fn attach_rejects_an_unreadable_dataset_path() {
        let workspace = tempfile::tempdir().unwrap();
        let state = AppState::with_test_defaults(
            workspace
                .path()
                .join("data")
                .to_str()
                .expect("utf-8 data dir"),
            Arc::new(MockEmbedder::new()),
        )
        .await
        .expect("open app state");

        let refusal = attach_dataset(
            State(state),
            Authorized::<ManageDatasets>::for_test(),
            RequestActor::new("api".to_owned()),
            Json(AttachDatasetRequest {
                path: "/definitely/not/a/dataset".to_owned(),
            }),
        )
        .await
        .expect_err("attaching an unreadable path must fail");
        assert_eq!(refusal.status, StatusCode::BAD_REQUEST);
        assert_eq!(refusal.body.code, "invalid_dataset");
    }

    /// Reindex by id resolves the source root from the catalog and starts a
    /// build without the caller repeating the raw path.
    #[tokio::test(flavor = "multi_thread")]
    async fn reindex_starts_a_build_for_a_registered_dataset_by_id() {
        let workspace = tempfile::tempdir().unwrap();
        let dataset_root = workspace.path().join("tiny_set");
        write_minimal_camera_free_dataset(&dataset_root);
        let state = AppState::with_test_defaults(
            workspace
                .path()
                .join("data")
                .to_str()
                .expect("utf-8 data dir"),
            Arc::new(MockEmbedder::new()),
        )
        .await
        .expect("open app state");

        // Register the root first (as a prior register/attach would have).
        let dataset_id = state
            .register_dataset_root(&pareto_api_types::DataScope::Public, &dataset_root, None)
            .await
            .expect("register the dataset root");
        assert_eq!(dataset_id, "tiny-set");

        let (status_code, response) = reindex_dataset(
            State(state.clone()),
            Authorized::<ManageDatasets>::for_test(),
            RequestActor::new("api".to_owned()),
            Path(dataset_id.clone()),
            Json(crate::dto::ReindexDatasetRequest::default()),
        )
        .await
        .expect("reindex starts a build");
        assert_eq!(status_code, StatusCode::ACCEPTED);
        assert_eq!(response.id, "tiny-set");
        assert_eq!(response.status, DatasetStatus::Indexing);
        assert!(
            !response.job_id.is_empty(),
            "a durable ingest job was created"
        );

        // The durable ingest job exists (the build is under way).
        assert!(
            state
                .latest_ingest_job(&public_dataset("tiny-set"))
                .await
                .expect("ingest job lookup")
                .is_some(),
            "reindex must create an ingest job"
        );
    }

    /// Reindexing an id that was never registered is a 404, before any build.
    #[tokio::test(flavor = "multi_thread")]
    async fn reindex_of_an_unknown_id_is_a_404() {
        let workspace = tempfile::tempdir().unwrap();
        let state = AppState::with_test_defaults(
            workspace
                .path()
                .join("data")
                .to_str()
                .expect("utf-8 data dir"),
            Arc::new(MockEmbedder::new()),
        )
        .await
        .expect("open app state");

        let refusal = reindex_dataset(
            State(state),
            Authorized::<ManageDatasets>::for_test(),
            RequestActor::new("api".to_owned()),
            Path("nope".to_owned()),
            Json(crate::dto::ReindexDatasetRequest::default()),
        )
        .await
        .expect_err("reindexing an unknown id must fail");
        assert_eq!(refusal.status, StatusCode::NOT_FOUND);
    }

    #[test]
    fn register_request_deserializes_the_kebab_case_sample_strategy() {
        let request: RegisterDatasetRequest = serde_json::from_str(
            r#"{"path":"/data/ds","max_episodes":500,"sample":"stratified-by-task"}"#,
        )
        .expect("register request with a sample strategy parses");
        assert_eq!(request.max_episodes, Some(500));
        assert_eq!(
            request.sample,
            Some(EpisodeSampleStrategyDto::StratifiedByTask)
        );

        for (wire, expected) in [
            ("first", EpisodeSampleStrategyDto::First),
            ("uniform", EpisodeSampleStrategyDto::Uniform),
            (
                "stratified-by-task",
                EpisodeSampleStrategyDto::StratifiedByTask,
            ),
        ] {
            let parsed: EpisodeSampleStrategyDto =
                serde_json::from_value(serde_json::Value::String(wire.to_owned()))
                    .unwrap_or_else(|error| panic!("wire {wire:?} must parse: {error}"));
            assert_eq!(parsed, expected);
        }
    }

    /// Proxy-mode triage enumerates episodes from the detail DTO; the
    /// indices must be the dataset's REAL (possibly non-contiguous) episode
    /// indices, not `0..episode_count`.
    #[tokio::test]
    async fn dataset_metadata_reports_real_non_contiguous_episode_indices() {
        let workspace = tempfile::tempdir().unwrap();
        let dataset_root = workspace.path().join("subset");
        write_camera_free_dataset_with_episodes(&dataset_root, &[0, 2, 5]);

        let metadata = read_dataset_metadata(&dataset_root).await;
        assert_eq!(metadata.episode_count, Some(3));
        assert_eq!(metadata.episode_indices, Some(vec![0, 2, 5]));
        assert_eq!(metadata.tasks, Some(vec!["pick the brick".to_owned()]));

        let unreadable = read_dataset_metadata(FilePath::new("/nonexistent/gone")).await;
        assert_eq!(unreadable.episode_count, None);
        assert_eq!(unreadable.episode_indices, None);
        assert_eq!(unreadable.tasks, None);
    }
}
