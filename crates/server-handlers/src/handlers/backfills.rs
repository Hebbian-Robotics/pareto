//! `POST /api/backfills` — submit one explicit artifact operation through the
//! same durable job control plane used by ingest and exports.

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use pareto_index::{BackfillSpec, OpenedIndex, backfill_spec_from_request};
use utoipa_axum::router::OpenApiRouter;
use utoipa_axum::routes;

use crate::auth::{Authorized, ManageDatasets};
use crate::backfill::{BackfillIndexTarget, BackfillJobSpec, BackfillOrigin};
use crate::dto::{ApiErrorBody, BackfillRequest, CreateBackfillRequest, CreateBackfillResponse};
use crate::error::ApiError;
use crate::events::RequestActor;
use crate::state::AppState;

pub(crate) fn api_routes() -> OpenApiRouter<AppState> {
    OpenApiRouter::new().routes(routes!(create_backfill))
}

/// Queue one backfill against the dataset's currently active complete index.
///
/// The request names one artifact. The server resolves request-level defaults
/// and snapshots the active build before returning. Execution-host settings
/// such as the RRD exporter command remain owned by the worker.
#[utoipa::path(
    post,
    path = "/api/backfills",
    request_body = CreateBackfillRequest,
    params(
        ("Authorization" = Option<String>, Header,
         description = "Bearer <legacy CLI operator credential>; required for dataset management in gated mode"),
        ("X-Pareto-Actor" = Option<String>, Header,
         description = "Acting agent/user recorded on the durable job (default \"api\")")
    ),
    responses(
        (status = 202, description = "Backfill job queued", body = CreateBackfillResponse),
        (status = 400, description = "Invalid artifact settings", body = ApiErrorBody),
        (status = 401, description = "Legacy CLI operator credential required or invalid (gated mode)", body = ApiErrorBody),
        (status = 404, description = "Unknown dataset id", body = ApiErrorBody),
        (status = 409, description = "Dataset has no complete active index, or a live backfill already covers overlapping episodes", body = ApiErrorBody)
    ),
    tag = "backfills"
)]
pub(crate) async fn create_backfill(
    State(state): State<AppState>,
    authorization: Authorized<ManageDatasets>,
    actor: RequestActor,
    Json(request): Json<CreateBackfillRequest>,
) -> Result<(StatusCode, Json<CreateBackfillResponse>), ApiError> {
    let dataset = authorization.scoped_dataset_id(&request.dataset)?;
    let actor = authorization.audit_actor(state.write_access(), &actor);
    let dataset_record = state.require_dataset(&dataset).await?;
    let operation = resolve_backfill_operation(request.operation)?;
    let index_root_storage = state.index_storage(&dataset);
    let active_snapshot = pareto_index::read_active_snapshot(&index_root_storage)
        .await
        .map_err(ApiError::internal)?;
    let active_build_storage = active_snapshot
        .build_storage(&index_root_storage)
        .map_err(ApiError::from_index_open_error)?;
    let active_index = OpenedIndex::open(active_build_storage)
        .await
        .map_err(ApiError::from_index_open_error)?;
    if !active_index.manifest().is_complete() {
        return Err(ApiError::conflict(
            "indexing_in_progress",
            format!(
                "dataset {:?} does not have a complete active index yet",
                request.dataset
            ),
        ));
    }

    let job_spec = BackfillJobSpec {
        origin: BackfillOrigin::Manual,
        dataset_root: dataset_record.dataset_root,
        target: BackfillIndexTarget::from_active_snapshot(&active_snapshot).ok_or_else(|| {
            ApiError::conflict("not_indexed", "dataset has no published active index")
        })?,
        operation,
        run_label: request.run_label,
    };
    let submission = job_spec
        .to_submission(&dataset, &actor)
        .map_err(|serialize_error| {
            ApiError::internal(format!(
                "cannot serialize the backfill job spec: {serialize_error}"
            ))
        })?;
    if let Some(contending_job_id) = state
        .live_backfill_contending_for_episode_metadata(&dataset, &submission, &job_spec.operation)
        .await?
    {
        return Err(ApiError::conflict(
            "backfill_contends_for_episode_metadata",
            format!(
                "backfill {contending_job_id:?} is live and covers overlapping episodes; two \
                 concurrent writers of one episode metadata row silently drop each other's \
                 renditions. Wait for it, or submit a disjoint episode range."
            ),
        ));
    }
    // Backfill ids are deterministic per (dataset, spec): an identical
    // submission adopts the live-or-succeeded execution instead of repeating
    // the work — the same silent dedupe the fan-out relies on.
    let start_outcome = state.start_job(submission).await?;
    Ok((
        StatusCode::ACCEPTED,
        Json(CreateBackfillResponse {
            job_id: start_outcome.job_id().to_owned(),
        }),
    ))
}

fn resolve_backfill_operation(request: BackfillRequest) -> Result<BackfillSpec, ApiError> {
    // Durable RRD work resolves its executable from the worker environment,
    // not the API process.
    backfill_spec_from_request(request, None).map_err(|settings_error| {
        ApiError::bad_request("invalid_backfill_settings", settings_error.to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_request_resolves_validated_defaults() {
        let operation = resolve_backfill_operation(BackfillRequest::Previews {
            preview_heights: None,
            preview_crf: None,
            episode_index: None,
            episode_range: None,
        })
        .expect("default preview settings are valid");
        let BackfillSpec::Previews {
            scope,
            preview_heights,
            preview_crf,
        } = operation
        else {
            panic!("expected previews operation");
        };
        assert_eq!(scope, pareto_index::EpisodeBackfillScope::All);
        assert!(!preview_heights.is_empty());
        assert_eq!(preview_crf, 20);
    }

    #[test]
    fn preview_request_with_an_episode_index_resolves_an_episode_scope() {
        let operation = resolve_backfill_operation(BackfillRequest::Previews {
            preview_heights: None,
            preview_crf: None,
            episode_index: Some(7),
            episode_range: None,
        })
        .expect("default preview settings are valid");
        let BackfillSpec::Previews { scope, .. } = operation else {
            panic!("expected previews operation");
        };
        assert_eq!(
            scope,
            pareto_index::EpisodeBackfillScope::Episode { episode_index: 7 }
        );
    }

    #[test]
    fn preview_request_rejects_invalid_quality_at_the_http_boundary() {
        let error = resolve_backfill_operation(BackfillRequest::Previews {
            preview_heights: Some(vec![480]),
            preview_crf: Some(52),
            episode_index: None,
            episode_range: None,
        })
        .expect_err("CRF above 51 must be rejected");
        assert_eq!(error.body.code, "invalid_backfill_settings");
    }

    #[test]
    fn manual_rrd_request_defers_command_resolution_to_the_worker() {
        assert_eq!(
            resolve_backfill_operation(BackfillRequest::Rrd)
                .expect("RRD request has no request-time settings"),
            BackfillSpec::Rrd {
                scope: pareto_index::EpisodeBackfillScope::All,
                rrd_export_command_override: None,
            }
        );
    }
}
