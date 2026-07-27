//! `POST /api/exports` and `GET /api/exports/{id}` — export episode subsets
//! as new `LeRobot` datasets. Exports are durable jobs on the configured
//! [`pareto_jobs::JobControlPlane`] (Temporal in production).

use std::path::{Path as FilePath, PathBuf};

use axum::Json;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use pareto_jobs::{JobKind, JobSubmission, JobView, ProjectedJobLifecycle};
use pareto_lerobot::DatasetSource;
use utoipa_axum::router::OpenApiRouter;
use utoipa_axum::routes;

use crate::auth::{Authorized, ExportData};
use crate::dto::{
    ApiErrorBody, CreateExportRequest, CreateExportResponse, ExportJobStatus, ExportReportDto,
    ExportStatusResponse,
};
use crate::error::ApiError;
use crate::events::{EventBody, RequestActor};
use crate::state::AppState;
use crate::worker::ExportJobSpec;

/// Default output video height (matches the fixture's native 480 pixels).
const DEFAULT_EXPORT_HEIGHT: u32 = 480;

pub(crate) fn api_routes() -> OpenApiRouter<AppState> {
    OpenApiRouter::new()
        .routes(routes!(create_export))
        .routes(routes!(get_export_status))
}

/// Start exporting a selection of episodes as a new `LeRobot` dataset.
///
/// The export runs asynchronously; poll `GET /api/exports/{id}`. Its job record
/// is persisted in the server's Postgres control plane. Execution is either
/// local or delegated to a queued worker according to deployment configuration.
/// Emits `export_created` now and `export_finished` / `export_failed` when the
/// job terminates. Mutating: in gated mode this requires the admin bearer token.
#[utoipa::path(
    post,
    path = "/api/exports",
    request_body = CreateExportRequest,
    params(
        ("Authorization" = Option<String>, Header,
         description = "Bearer <legacy CLI operator credential>; required for exports in gated mode"),
        ("X-Pareto-Actor" = Option<String>, Header,
         description = "Acting agent/user recorded on the export events (default \"api\")")
    ),
    responses(
        (status = 202, description = "Export job queued", body = CreateExportResponse),
        (status = 400, description = "Empty selection, odd height, or an existing destination", body = ApiErrorBody),
        (status = 401, description = "Legacy CLI operator credential required or invalid (gated mode)", body = ApiErrorBody),
        (status = 404, description = "Unknown dataset id", body = ApiErrorBody),
        (status = 501, description = "This deployment hosts only the index, not the raw dataset files an export needs (raw_dataset_unavailable)", body = ApiErrorBody)
    ),
    tag = "exports"
)]
pub(crate) async fn create_export(
    State(state): State<AppState>,
    authorization: Authorized<ExportData>,
    actor: RequestActor,
    Json(request): Json<CreateExportRequest>,
) -> Result<(StatusCode, Json<CreateExportResponse>), ApiError> {
    let scope = authorization.scope();
    let dataset = authorization.scoped_dataset_id(&request.dataset)?;
    let actor = authorization.audit_actor(state.write_access(), &actor);
    let record = state.require_dataset(&dataset).await?;
    if request.episode_indices.is_empty() {
        return Err(ApiError::bad_request(
            "invalid_episodes",
            "episode_indices must not be empty",
        ));
    }
    let export_height = request.height.unwrap_or(DEFAULT_EXPORT_HEIGHT);
    if export_height < 2 || !export_height.is_multiple_of(2) {
        return Err(ApiError::bad_request(
            "invalid_height",
            format!("height must be an even number >= 2 (h264 yuv420p), got {export_height}"),
        ));
    }

    // Exporting reads the RAW dataset files. A stateless deployment that hosts
    // only the derived index cannot serve exports; surface a clear
    // raw_dataset_unavailable up front instead of queuing a job that fails.
    let dataset_root_probe = PathBuf::from(&record.dataset_root);
    let raw_dataset_present =
        tokio::task::spawn_blocking(move || raw_dataset_root_present(&dataset_root_probe))
            .await
            .map_err(ApiError::from_join_error)?;
    if !raw_dataset_present {
        return Err(ApiError::raw_dataset_unavailable(&format!(
            "dataset root {} is not present on this server",
            record.dataset_root
        )));
    }

    let validation_dest = PathBuf::from(&request.dest_path);
    tokio::task::spawn_blocking(move || validate_export_destination(&validation_dest))
        .await
        .map_err(ApiError::from_join_error)??;

    let job_spec = ExportJobSpec {
        dataset_root: record.dataset_root,
        episode_indices: request.episode_indices.clone(),
        dest_path: request.dest_path,
        height: export_height,
    };
    let job_spec = serde_json::to_value(&job_spec).map_err(|serialize_error| {
        ApiError::internal(format!(
            "cannot serialize the export job spec: {serialize_error}"
        ))
    })?;
    // Export ids are unique per submission — start_job always begins a new
    // execution (starting is atomic; a dropped request cannot strand a job).
    let start_outcome = state
        .start_job(JobSubmission {
            dataset,
            kind: JobKind::Export,
            spec: job_spec,
            actor: actor.clone(),
        })
        .await?;
    let export_job_id = start_outcome.job_id().to_owned();
    state.emit_event(
        scope,
        &actor,
        EventBody::ExportCreated {
            export_id: export_job_id.clone(),
            dataset: request.dataset,
            episode_count: request.episode_indices.len(),
        },
    );

    Ok((
        StatusCode::ACCEPTED,
        Json(CreateExportResponse {
            export_id: export_job_id,
        }),
    ))
}

/// Status of one export job.
#[utoipa::path(
    get,
    path = "/api/exports/{id}",
    params(
        ("id" = String, Path, description = "Export job id"),
        ("Authorization" = Option<String>, Header,
         description = "Bearer <legacy CLI operator credential>; required for exports in gated mode")
    ),
    responses(
        (status = 200, description = "Export job status", body = ExportStatusResponse),
        (status = 401, description = "Legacy CLI operator credential required or invalid (gated mode)", body = ApiErrorBody),
        (status = 404, description = "Unknown export id", body = ApiErrorBody)
    ),
    tag = "exports"
)]
pub(crate) async fn get_export_status(
    State(state): State<AppState>,
    authorization: Authorized<ExportData>,
    Path(export_id): Path<String>,
) -> Result<Json<ExportStatusResponse>, ApiError> {
    let job = state
        .job_view(authorization.scope(), &export_id)
        .await?
        .filter(|job| job.kind == JobKind::Export)
        .ok_or_else(|| {
            ApiError::not_found(
                "export_not_found",
                format!("no export job with id {export_id:?}"),
            )
        })?;
    Ok(Json(export_status_response(&job)))
}

/// The destination must not exist. The worker publishes a completed staging
/// directory with one atomic rename; accepting an existing empty directory
/// would require deleting or replacing user-owned metadata and ACLs.
fn validate_export_destination(dest_path: &FilePath) -> Result<(), ApiError> {
    match std::fs::symlink_metadata(dest_path) {
        Err(metadata_error) if metadata_error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(metadata_error) => Err(ApiError::bad_request(
            "invalid_dest_path",
            format!(
                "cannot inspect dest_path {}: {metadata_error}",
                dest_path.display()
            ),
        )),
        Ok(_) => Err(ApiError::bad_request(
            "dest_already_exists",
            format!(
                "dest_path {} already exists; choose a path that does not exist",
                dest_path.display()
            ),
        )),
    }
}

/// Whether the raw dataset at `dataset_root` is reachable for an export on THIS
/// server. A local root must exist as a directory on the local filesystem (the
/// historical check, unchanged). An object-store root (`gs://…`) cannot be
/// cheaply stat'd, so it is treated as present and any real fetch failure is
/// surfaced by the export job itself. An unparseable root is not present.
///
/// Runtime-bound for an object-store root (parsing opens the store handle), so
/// this runs on a `spawn_blocking` thread.
fn raw_dataset_root_present(dataset_root: &FilePath) -> bool {
    let source_str = dataset_root.to_string_lossy();
    match DatasetSource::parse(&source_str, &crate::gcs_auth_from_env()) {
        Ok(DatasetSource::Local(path)) => path.is_dir(),
        Ok(DatasetSource::ObjectStore(_)) => true,
        Err(_) => false,
    }
}

/// Maps a durable export job view onto the wire status. The report of a
/// finished export IS the job's terminal result (its final progress); a
/// cancelled job surfaces as failed with a fixed reason.
fn export_status_response(job: &JobView) -> ExportStatusResponse {
    match &job.lifecycle {
        ProjectedJobLifecycle::Queued => ExportStatusResponse {
            status: ExportJobStatus::Queued,
            report: None,
            error: None,
        },
        ProjectedJobLifecycle::Running { .. } => ExportStatusResponse {
            status: ExportJobStatus::Running,
            report: None,
            error: None,
        },
        ProjectedJobLifecycle::Succeeded { result, .. } => ExportStatusResponse {
            status: ExportJobStatus::Done,
            report: result
                .clone()
                .and_then(|report| serde_json::from_value::<ExportReportDto>(report).ok()),
            error: None,
        },
        ProjectedJobLifecycle::Failed { error, .. } => ExportStatusResponse {
            status: ExportJobStatus::Failed,
            report: None,
            error: error.clone(),
        },
        ProjectedJobLifecycle::Cancelled { .. } => ExportStatusResponse {
            status: ExportJobStatus::Failed,
            report: None,
            error: Some("export job was cancelled".to_owned()),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn destination_validation_accepts_only_a_path_that_does_not_exist() {
        let workspace = tempfile::tempdir().unwrap();

        let missing_dest = workspace.path().join("not-created-yet");
        assert!(validate_export_destination(&missing_dest).is_ok());

        let empty_dir = workspace.path().join("empty");
        std::fs::create_dir(&empty_dir).unwrap();
        let refusal = validate_export_destination(&empty_dir).unwrap_err();
        assert_eq!(refusal.body.code, "dest_already_exists");

        let occupied_dir = workspace.path().join("occupied");
        std::fs::create_dir(&occupied_dir).unwrap();
        std::fs::write(occupied_dir.join("something.txt"), "hi").unwrap();
        let refusal = validate_export_destination(&occupied_dir).unwrap_err();
        assert_eq!(refusal.body.code, "dest_already_exists");

        let file_dest = workspace.path().join("a-file");
        std::fs::write(&file_dest, "hi").unwrap();
        let refusal = validate_export_destination(&file_dest).unwrap_err();
        assert_eq!(refusal.body.code, "dest_already_exists");
    }
}
