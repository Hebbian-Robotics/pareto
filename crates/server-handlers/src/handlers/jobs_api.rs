//! First-class dataset pipeline submission and durable job inspection.

use std::str::FromStr;

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use serde::Deserialize;
use pareto_jobs::{
    JobDatasetSelection, JobKind, JobListFilter, JobStartOutcome, JobStatus, JobSubmission,
};
use strum::VariantNames;
use utoipa::IntoParams;
use utoipa_axum::router::OpenApiRouter;
use utoipa_axum::routes;

use crate::auth::{Authorized, ManageJobs};
use crate::dataset_pipeline::{AcquisitionJobSpec, ConversionJobSpec};
use crate::dto::{
    ApiErrorBody, CreateAcquisitionJobRequest, CreateConversionJobRequest, CreateJobResponse,
    JobRecordDto, JobsResponse, job_record_dto,
};
use crate::error::ApiError;
use crate::events::RequestActor;
use crate::state::AppState;

pub(crate) fn api_routes() -> OpenApiRouter<AppState> {
    OpenApiRouter::new()
        .routes(routes!(create_acquisition_job))
        .routes(routes!(create_conversion_job))
        .routes(routes!(list_jobs))
        .routes(routes!(get_job))
        .routes(routes!(cancel_job))
}

/// Queue exact-file source acquisition into durable object storage.
#[utoipa::path(
    post,
    path = "/api/jobs/acquisitions",
    request_body = CreateAcquisitionJobRequest,
    params(
        ("Authorization" = Option<String>, Header,
         description = "Bearer <legacy CLI operator credential>; required for job management in gated mode"),
        ("X-Pareto-Actor" = Option<String>, Header,
         description = "Acting agent/user recorded on the durable job (default \"api\")")
    ),
    responses(
        (status = 202, description = "Acquisition job queued", body = CreateJobResponse),
        (status = 400, description = "Invalid acquisition specification", body = ApiErrorBody),
        (status = 401, description = "Legacy CLI operator credential required or invalid", body = ApiErrorBody),
        (status = 409, description = "Dataset already has a live acquisition", body = ApiErrorBody)
    ),
    tag = "jobs"
)]
pub(crate) async fn create_acquisition_job(
    State(state): State<AppState>,
    authorization: Authorized<ManageJobs>,
    actor: RequestActor,
    Json(request): Json<CreateAcquisitionJobRequest>,
) -> Result<(StatusCode, Json<CreateJobResponse>), ApiError> {
    let scope = authorization.scope().clone();
    let actor = authorization.audit_actor(state.write_access(), &actor);
    let (dataset_id, spec) =
        AcquisitionJobSpec::parse_request(request).map_err(|validation_error| {
            ApiError::bad_request("invalid_acquisition", validation_error)
        })?;
    // The exact file list moves into durable storage before the spec rides
    // any workflow payload — a spec carrying tens of thousands of paths
    // would blow Temporal's gRPC limits once staged chunks fan out.
    let spec = crate::dataset_pipeline::stage_acquisition_file_list(spec)
        .await
        .map_err(|staging_error| ApiError::bad_request("invalid_acquisition", staging_error))?;
    let job_id =
        spawn_pipeline_job(state, scope, JobKind::Acquisition, dataset_id, spec, actor).await?;
    Ok((StatusCode::ACCEPTED, Json(CreateJobResponse { job_id })))
}

/// Queue typed conversion of a completed immutable acquisition.
#[utoipa::path(
    post,
    path = "/api/jobs/conversions",
    request_body = CreateConversionJobRequest,
    params(
        ("Authorization" = Option<String>, Header,
         description = "Bearer <legacy CLI operator credential>; required for job management in gated mode"),
        ("X-Pareto-Actor" = Option<String>, Header,
         description = "Acting agent/user recorded on the durable job (default \"api\")")
    ),
    responses(
        (status = 202, description = "Conversion job queued", body = CreateJobResponse),
        (status = 400, description = "Invalid conversion specification", body = ApiErrorBody),
        (status = 401, description = "Legacy CLI operator credential required or invalid", body = ApiErrorBody),
        (status = 409, description = "Dataset already has a live conversion", body = ApiErrorBody)
    ),
    tag = "jobs"
)]
pub(crate) async fn create_conversion_job(
    State(state): State<AppState>,
    authorization: Authorized<ManageJobs>,
    actor: RequestActor,
    Json(request): Json<CreateConversionJobRequest>,
) -> Result<(StatusCode, Json<CreateJobResponse>), ApiError> {
    let scope = authorization.scope().clone();
    let actor = authorization.audit_actor(state.write_access(), &actor);
    let (dataset_id, spec) =
        ConversionJobSpec::parse_request(request).map_err(|validation_error| {
            ApiError::bad_request("invalid_conversion", validation_error)
        })?;
    let job_id =
        spawn_pipeline_job(state, scope, JobKind::Conversion, dataset_id, spec, actor).await?;
    Ok((StatusCode::ACCEPTED, Json(CreateJobResponse { job_id })))
}

async fn spawn_pipeline_job<Spec: serde::Serialize + Send + 'static>(
    state: AppState,
    scope: pareto_api_types::DataScope,
    kind: JobKind,
    dataset_id: String,
    spec: Spec,
    actor: String,
) -> Result<String, ApiError> {
    let serialized_spec = serde_json::to_value(spec).map_err(|serialize_error| {
        ApiError::internal(format!(
            "cannot serialize {kind:?} job spec: {serialize_error}"
        ))
    })?;
    let dataset = super::scoped_dataset_id(&scope, &dataset_id)?;
    let submission = JobSubmission {
        dataset,
        kind,
        spec: serialized_spec,
        actor,
    };
    let start_outcome = state.start_job(submission).await?;
    match start_outcome {
        JobStartOutcome::Started(job_id) => Ok(job_id),
        // The deterministic singleton id already has a live execution.
        JobStartOutcome::AlreadyExists { .. } => {
            let (error_code, operation) = match kind {
                JobKind::Acquisition => ("already_acquiring", "being acquired"),
                JobKind::Conversion => ("already_converting", "being converted"),
                JobKind::Ingest => ("already_indexing", "being indexed"),
                JobKind::Export | JobKind::Backfill => {
                    ("job_already_running", "processed by a singleton job")
                }
            };
            Err(ApiError::conflict(
                error_code,
                format!("dataset {dataset_id:?} is already {operation}"),
            ))
        }
    }
}

/// Query parameters of `GET /api/jobs`; absent parameters do not constrain.
#[derive(Debug, Deserialize, IntoParams)]
pub(crate) struct JobsQueryParams {
    /// Only jobs for this dataset id.
    dataset: Option<String>,
    /// Only jobs in this state: `queued`, `running`, `succeeded`, `failed`,
    /// or `cancelled`.
    status: Option<String>,
    /// Only jobs of this kind: `acquisition`, `conversion`, `ingest`,
    /// `export`, or `backfill`.
    kind: Option<String>,
}

/// List job records, newest first, optionally filtered by dataset and status.
#[utoipa::path(
    get,
    path = "/api/jobs",
    params(
        JobsQueryParams,
        ("Authorization" = Option<String>, Header,
         description = "Bearer <legacy CLI operator credential>; required for job management in gated mode")
    ),
    responses(
        (status = 200, description = "Matching job records, newest first", body = JobsResponse),
        (status = 400, description = "Unknown status filter value", body = ApiErrorBody),
        (status = 401, description = "Legacy CLI operator credential required or invalid (gated mode)", body = ApiErrorBody)
    ),
    tag = "jobs"
)]
pub(crate) async fn list_jobs(
    State(state): State<AppState>,
    authorization: Authorized<ManageJobs>,
    Query(params): Query<JobsQueryParams>,
) -> Result<Json<JobsResponse>, ApiError> {
    let status = params.status.as_deref().map(parse_job_status).transpose()?;
    let kind = params.kind.as_deref().map(parse_job_kind).transpose()?;
    let dataset_selection = match params.dataset {
        Some(dataset_id) => JobDatasetSelection::One(authorization.scoped_dataset_id(&dataset_id)?),
        None => JobDatasetSelection::AllInScope(authorization.scope().clone()),
    };
    let jobs = state
        .job_views(JobListFilter {
            dataset_selection,
            kind,
            status,
        })
        .await?;
    Ok(Json(JobsResponse {
        jobs: jobs.into_iter().map(job_record_dto).collect(),
    }))
}

/// One job record by id.
#[utoipa::path(
    get,
    path = "/api/jobs/{id}",
    params(
        ("id" = String, Path, description = "Job id"),
        ("Authorization" = Option<String>, Header,
         description = "Bearer <legacy CLI operator credential>; required for job management in gated mode")
    ),
    responses(
        (status = 200, description = "The job record", body = JobRecordDto),
        (status = 401, description = "Legacy CLI operator credential required or invalid (gated mode)", body = ApiErrorBody),
        (status = 404, description = "Unknown job id", body = ApiErrorBody)
    ),
    tag = "jobs"
)]
pub(crate) async fn get_job(
    State(state): State<AppState>,
    authorization: Authorized<ManageJobs>,
    Path(job_id): Path<String>,
) -> Result<Json<JobRecordDto>, ApiError> {
    let job = state
        .job_view(authorization.scope(), &job_id)
        .await?
        .ok_or_else(|| {
            ApiError::not_found("job_not_found", format!("no job with id {job_id:?}"))
        })?;
    Ok(Json(job_record_dto(job)))
}

/// Request cancellation of a live job. Terminal jobs are an idempotent no-op.
#[utoipa::path(
    post,
    path = "/api/jobs/{id}/cancel",
    params(
        ("id" = String, Path, description = "Job id"),
        ("Authorization" = Option<String>, Header,
         description = "Bearer <legacy CLI operator credential>; required for job management in gated mode")
    ),
    responses(
        (status = 202, description = "Cancellation requested"),
        (status = 401, description = "Legacy CLI operator credential required or invalid (gated mode)", body = ApiErrorBody),
        (status = 404, description = "Unknown job id", body = ApiErrorBody)
    ),
    tag = "jobs"
)]
pub(crate) async fn cancel_job(
    State(state): State<AppState>,
    authorization: Authorized<ManageJobs>,
    Path(job_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    state.cancel_job(authorization.scope(), &job_id).await?;
    Ok(StatusCode::ACCEPTED)
}

/// Parses the wire kind filter at the boundary.
fn parse_job_kind(kind: &str) -> Result<JobKind, ApiError> {
    JobKind::from_str(kind).map_err(|_unknown_kind| {
        ApiError::bad_request(
            "invalid_parameter",
            format!(
                "kind must be one of {}, got {kind:?}",
                JobKind::VARIANTS.join("|")
            ),
        )
    })
}

/// Parses the wire status filter at the boundary.
fn parse_job_status(status: &str) -> Result<JobStatus, ApiError> {
    JobStatus::from_str(status).map_err(|_unknown_status| {
        ApiError::bad_request(
            "invalid_parameter",
            format!(
                "status must be one of {}, got {status:?}",
                JobStatus::VARIANTS.join("|")
            ),
        )
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use pareto_embed::MockEmbedder;
    use pareto_jobs::{
        InMemoryCatalog, InMemoryJobControlPlane, JobControlPlane, JobView, ProjectedJobLifecycle,
    };

    use super::*;
    use crate::WriteAccess;
    use crate::dto::JobStatusDto;

    /// A retrying ingest keeps its `running` status while the record carries
    /// why the previous attempt died (`JobRecordDto.error`).
    #[tokio::test]
    async fn a_retrying_ingest_record_is_running_with_the_prior_attempt_error() {
        let data_directory = tempfile::tempdir().expect("temporary data directory");
        let job_control_plane = InMemoryJobControlPlane::new();
        let state = AppState::with_control_plane(
            data_directory.path().to_str().expect("utf-8 data dir"),
            Arc::new(MockEmbedder::new()),
            WriteAccess::Open,
            Arc::new(InMemoryCatalog::new()),
            Arc::clone(&job_control_plane) as Arc<dyn JobControlPlane>,
        )
        .await
        .expect("open app state");
        job_control_plane.upsert_view(JobView {
            dataset: pareto_api_types::ScopedDatasetId::parse(
                pareto_api_types::DataScope::Public,
                "folding",
            )
            .expect("valid dataset"),
            id: "ingest-folding".to_owned(),
            kind: JobKind::Ingest,
            spec: serde_json::json!({}),
            lifecycle: ProjectedJobLifecycle::Running {
                attempts: 2,
                progress: None,
                last_attempt_failure: Some("embed endpoint refused connection".to_owned()),
            },
            run_id: Some("run-1".to_owned()),
            build_dir: None,
            actor: "tester".to_owned(),
            created_at_unix_secs: 1,
            updated_at_unix_secs: 2,
        });

        let Json(record) = get_job(
            State(state),
            Authorized::<ManageJobs>::for_test(),
            Path("ingest-folding".to_owned()),
        )
        .await
        .expect("job record");

        assert_eq!(record.status, JobStatusDto::Running);
        assert_eq!(record.attempts, 2);
        assert_eq!(
            record.error.as_deref(),
            Some("embed endpoint refused connection")
        );
    }

    #[test]
    fn status_filter_parses_every_state_and_rejects_unknowns() {
        assert_eq!(parse_job_status("queued").unwrap(), JobStatus::Queued);
        assert_eq!(parse_job_status("running").unwrap(), JobStatus::Running);
        assert_eq!(parse_job_status("succeeded").unwrap(), JobStatus::Succeeded);
        assert_eq!(parse_job_status("failed").unwrap(), JobStatus::Failed);
        assert_eq!(parse_job_status("cancelled").unwrap(), JobStatus::Cancelled);
        let refusal = parse_job_status("finished").unwrap_err();
        assert_eq!(refusal.body.code, "invalid_parameter");
    }
}
