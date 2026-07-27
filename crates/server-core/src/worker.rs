//! Job execution: the ONE code path that runs a delivered job, shared by the
//! production Temporal worker and the in-memory test control plane.
//!
//! [`job_executor`] builds the [`JobExecutor`] callback. One delivery hands it
//! everything it needs (`JobExecutionRequest`: spec, kind, dataset, run id,
//! attempt) plus a progress sink; the executor's return value IS the job's
//! terminal outcome. There is no job record to claim or finish — Temporal owns
//! execution state — so redelivery safety comes from idempotent artifacts:
//! ingest attempts of one run share a per-run build directory and resume it,
//! exports publish attempt-scoped staging directories atomically and recover
//! completed artifacts, and backfill completions are atomic with the delivery
//! result.
//!
//! Failures are typed by retryability: a business outcome
//! ([`FailureRetry::BusinessTerminal`]) fails the job immediately with its
//! message, while infrastructure trouble ([`FailureRetry::Transient`]) lets
//! the control plane redeliver with backoff.
//!
//! Full-rate progress flows to the [`JobProgressReporter`] as executor-liveness
//! pulses. Temporal coalesces those into heartbeat details readable through job
//! views, while the same stream feeds the in-memory broadcast for low-latency
//! SSE on the process running the build.

use std::fs::OpenOptions;
use std::future::Future;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use serde::{Deserialize, Serialize};
use pareto_index::{BackfillSpec, OpenedIndex, RRD_EXPORT_CMD_ENV_VAR};
use pareto_jobs::{
    JobCancellationSignal, JobExecutionFailure, JobExecutionRequest, JobExecutor, JobKind,
    JobProgressReporter,
};
use pareto_lerobot::{
    Dataset, DatasetOpenProgress, EXPORT_STAGING_OWNERSHIP_MANIFEST_FILE_NAME,
    ExportDestinationProblem, ExportEpisodes, ExportInputsMaterialized, ExportReport, LerobotError,
    export_subset,
};

use crate::WorkerExecutionConfig;
use crate::backfill::{BackfillCompletion, BackfillIndexTarget, BackfillJobSpec, BackfillOrigin};
use crate::dto::ExportReportDto;
use crate::events::{EventBody, PUBLIC_EXPORT_FAILURE_MESSAGE};
use crate::state::AppState;

/// A completed staging dataset carries this proof before it can atomically
/// replace the user-visible export destination.
const EXPORT_COMPLETION_MANIFEST_FILE_NAME: &str = ".pareto-export-complete.json";
const EXPORT_COMPLETION_MANIFEST_VERSION: u32 = 1;
const EXPORT_STAGING_OWNERSHIP_MANIFEST_VERSION: u32 = 1;
const EXPORT_STAGING_FILE_NAME_PREFIX: &str = ".pareto-export-";
const EXPORT_PROGRESS_OBSERVATION_INTERVAL: std::time::Duration =
    std::time::Duration::from_secs(10);
// COORDINATE: exceeds twice temporal::JOB_START_TO_CLOSE_TIMEOUT, so a normal
// activity cannot still own an incomplete directory when cleanup becomes legal.
const EXPORT_STAGING_STALE_AFTER: std::time::Duration = std::time::Duration::from_hours(14 * 24);

/// Parameters of one export job, serialized as the submission's spec. The
/// request-time validations (dataset registered, raw dataset present, even
/// height, nonexistent destination) already passed; the worker re-verifies
/// nothing it cannot verify better than the export itself.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportJobSpec {
    /// Canonical root of the source dataset (a local path or `gs://…` URI).
    pub dataset_root: String,
    /// Episodes to export.
    pub episode_indices: Vec<u32>,
    /// Destination directory of the new `LeRobot` dataset.
    pub dest_path: String,
    /// Output video height (even, >= 2).
    pub height: u32,
}

#[derive(Debug, Serialize, Deserialize)]
struct ExportCompletionManifest {
    version: u32,
    export_id: String,
    spec: ExportJobSpec,
    episodes_written: u32,
    frames_written: u64,
}

/// Proof that a staging directory belongs to one exact Pareto export attempt.
/// Recursive cleanup is forbidden unless this manifest parses and its fields
/// reproduce the directory's exact path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ExportStagingOwnershipManifest {
    version: u32,
    export_id: String,
    attempt_number: u32,
    spec: ExportJobSpec,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ExportFilesystemProgress {
    files_observed: u64,
    bytes_observed: u64,
}

#[derive(Debug)]
enum ExportAttemptFailure {
    BusinessTerminal(String),
    Transient(String),
    CancelledBeforePublication,
}

/// Publication is the only side effect that escapes an attempt-specific
/// staging directory. Dropping the async executor on Temporal cancellation
/// revokes that permission; a blocking writer that was already detached can
/// finish its staging dataset, but it cannot expose partial output.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportPublicationState {
    Allowed,
    Publishing,
    Cancelled,
    Published,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportPublicationClaimOutcome {
    Claimed,
    Cancelled,
    AlreadyPublished,
    AlreadyPublishing,
}

struct ExportPublicationFence {
    state: AtomicU8,
}

impl ExportPublicationFence {
    fn new() -> Self {
        Self {
            state: AtomicU8::new(ExportPublicationState::Allowed as u8),
        }
    }

    fn cancel(&self) {
        let _ = self.state.compare_exchange(
            ExportPublicationState::Allowed as u8,
            ExportPublicationState::Cancelled as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    fn claim_publication(&self) -> ExportPublicationClaimOutcome {
        match self.state.compare_exchange(
            ExportPublicationState::Allowed as u8,
            ExportPublicationState::Publishing as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => ExportPublicationClaimOutcome::Claimed,
            Err(current_state) if current_state == ExportPublicationState::Cancelled as u8 => {
                ExportPublicationClaimOutcome::Cancelled
            }
            Err(current_state) if current_state == ExportPublicationState::Published as u8 => {
                ExportPublicationClaimOutcome::AlreadyPublished
            }
            Err(current_state) if current_state == ExportPublicationState::Publishing as u8 => {
                ExportPublicationClaimOutcome::AlreadyPublishing
            }
            Err(unexpected_state) => {
                unreachable!("export publication fence entered invalid state {unexpected_state}")
            }
        }
    }

    fn record_publication_succeeded(&self) {
        self.state
            .store(ExportPublicationState::Published as u8, Ordering::Release);
    }

    fn record_publication_failed(&self) {
        self.state
            .store(ExportPublicationState::Cancelled as u8, Ordering::Release);
    }
}

struct ExportPublicationCancellationGuard {
    publication_permission: Arc<ExportPublicationFence>,
}

impl ExportPublicationCancellationGuard {
    fn new() -> Self {
        Self {
            publication_permission: Arc::new(ExportPublicationFence::new()),
        }
    }

    fn publication_permission(&self) -> Arc<ExportPublicationFence> {
        Arc::clone(&self.publication_permission)
    }
}

impl Drop for ExportPublicationCancellationGuard {
    fn drop(&mut self) {
        // A publication that already claimed the fence wins, but cancellation
        // never waits behind its potentially slow filesystem rename.
        self.publication_permission.cancel();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackfillTargetStatus {
    Active,
    Superseded,
}

/// The outcome type every job runner returns: the terminal result recorded as
/// the job's final progress, or a typed failure.
pub(crate) type JobRunOutcome = Result<serde_json::Value, JobExecutionFailure>;

/// Builds the one [`JobExecutor`] shared by the production Temporal worker
/// and test harnesses. Class routing is the task queue's concern (a standard
/// worker never sees acquisition or conversion deliveries); redelivery of
/// completed work cannot happen within a run, so there are no claim guards.
/// Worker resources are unused here since every resource-bearing kind moved
/// to the staged executor; the parameter stays so wiring remains uniform.
#[must_use]
pub fn job_executor(state: AppState, _worker_execution: WorkerExecutionConfig) -> JobExecutor {
    Arc::new(move |request, reporter| {
        let state = state.clone();
        Box::pin(async move {
            match request.kind {
                // start_job routes these kinds to ParetoStagedJobWorkflow
                // (see `crate::staged_worker`), so a plain delivery cannot
                // exist; fail loud if one ever appears.
                JobKind::Acquisition | JobKind::Conversion | JobKind::Ingest => {
                    Err(JobExecutionFailure::business_terminal(format!(
                        "impossible plain delivery of {:?}: start_job routes this kind to the \
                         staged workflow",
                        request.kind
                    )))
                }
                JobKind::Export => run_export_job(state, request, reporter).await,
                JobKind::Backfill => {
                    // Bound concurrent backfill executions per process; the
                    // delivery keeps heartbeating while queued on the permit
                    // (the transport's heartbeat loop wraps this future).
                    let backfill_execution_permit = state.acquire_backfill_execution_permit().await;
                    let outcome = run_backfill_job(state.clone(), request, reporter).await;
                    drop(backfill_execution_permit);
                    outcome
                }
            }
        })
    })
}

// ---------------------------------------------------------------------------
// Ingest
// ---------------------------------------------------------------------------

/// Decides whether a failed `build_index` run is REDELIVERED
/// ([`JobExecutionFailure::transient`]) instead of terminally failed.
///
/// The build's three remote dependencies all recover on their own: the GPU
/// decode sidecar and the SigLIP gateway crash-restart within seconds, and a
/// stalled GCS body stream is a dead connection a fresh attempt re-issues.
/// The redelivered attempt reclaims this job's build directory and resumes
/// from its written frames. Everything else (contract violations,
/// deterministic decode rejections, invalid configs) stays terminal so real
/// regressions fail loud instead of retrying forever.
pub(crate) fn index_build_failure_is_transient(build_error: &pareto_index::IndexError) -> bool {
    match build_error {
        pareto_index::IndexError::GpuDecode { kind, .. } => {
            *kind == pareto_index::GpuDecodeFailureKind::SidecarUnavailable
        }
        pareto_index::IndexError::Storage(storage_error) => matches!(
            storage_error,
            // A dead body stream or a wedged RPC: both are connection-level
            // failures a fresh attempt (usually on another worker) re-issues.
            pareto_storage::StorageError::StreamStalled { .. }
                | pareto_storage::StorageError::OperationDeadlineExceeded { .. }
        ),
        // A step deadline fired on a single object-store/Lance operation: a
        // dead connection or a wedged commit, never bad data. Redeliver so the
        // attempt resumes from its checkpoint (usually on another worker).
        pareto_index::IndexError::StepTimeout { .. } => true,
        pareto_index::IndexError::Embed(embed_error) => match embed_error {
            pareto_embed::EmbedError::Http(_) => true,
            pareto_embed::EmbedError::Api { status, .. } => {
                matches!(status, 408 | 429) || *status >= 500
            }
            _ => false,
        },
        _ => false,
    }
}

/// Best-effort precompute of the `consistency.json` sidecar after a successful
/// build, so the serve path reads a small cached JSON instead of rescanning
/// every parquet plus the pooled table per request. A failure is logged, never
/// propagated: the report is still computable on demand.
pub(crate) async fn precompute_consistency_sidecar(
    dataset_id: &str,
    build_storage: &pareto_storage::Storage,
    dataset: &Dataset,
    reporter: &Arc<dyn JobProgressReporter>,
) {
    // The precompute walks every episode's trajectory parquet; on a full-scale
    // dataset that legitimately outlives the executor-stall window, so tick
    // liveness on wall-clock cadence for its duration (the compute itself is
    // best-effort and internally bounded per episode read).
    let liveness_reporter = Arc::clone(reporter);
    let liveness_ticker = tokio::spawn(async move {
        let mut tick_interval = tokio::time::interval(std::time::Duration::from_mins(1));
        tick_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut elapsed_ticks: u64 = 0;
        loop {
            tick_interval.tick().await;
            elapsed_ticks += 1;
            liveness_reporter.record_progress(serde_json::json!({
                "consistency_precompute": { "elapsed_ticks": elapsed_ticks }
            }));
        }
    });
    // The index is opened from the just-built build directory so the sidecar
    // lands beside its manifest (inside the published build).
    match OpenedIndex::open(build_storage.clone()).await {
        Ok(index) => {
            if let Err(sidecar_error) =
                pareto_analytics::refresh_consistency_sidecar(&index, dataset).await
            {
                tracing::warn!(
                    dataset_id,
                    error = %sidecar_error,
                    "failed to precompute the consistency sidecar"
                );
            }
        }
        Err(open_error) => {
            tracing::warn!(
                dataset_id,
                error = %open_error,
                "could not reopen the fresh index to precompute consistency"
            );
        }
    }
    liveness_ticker.abort();
}

// ---------------------------------------------------------------------------
// Backfills
// ---------------------------------------------------------------------------

async fn backfill_target_status(
    state: &AppState,
    dataset: &pareto_api_types::ScopedDatasetId,
    target: &BackfillIndexTarget,
) -> Result<(BackfillTargetStatus, pareto_index::ActiveBuildSnapshot), JobExecutionFailure> {
    pareto_index::read_active_snapshot(&state.index_storage(dataset))
        .await
        .map(|active_snapshot| {
            let status = if target.matches_active_snapshot(&active_snapshot) {
                BackfillTargetStatus::Active
            } else {
                BackfillTargetStatus::Superseded
            };
            (status, active_snapshot)
        })
        .map_err(|pointer_error| {
            // A storage read failure says nothing about the work itself;
            // redelivery re-verifies against a healthy backend.
            JobExecutionFailure::transient(format!(
                "cannot verify the backfill job's target build: {pointer_error}"
            ))
        })
}

async fn open_backfill_dataset(
    dataset_root: &str,
    reporter: &Arc<dyn JobProgressReporter>,
) -> Result<Dataset, String> {
    let dataset_path = PathBuf::from(dataset_root);
    let backfill_open_reporter = Arc::clone(reporter);
    crate::open_registered_dataset_with_progress(&dataset_path, move |progress| {
        record_job_dataset_open_progress(backfill_open_reporter.as_ref(), "backfill", progress);
    })
    .await
    .map_err(|open_error| format!("cannot open the backfill dataset: {open_error}"))
}

/// Resolves execution-host configuration without changing the durable request
/// recorded for the caller. Only manual RRD jobs defer command ownership to
/// the worker; ingest children already captured the ingest worker's setting in
/// their spec when the published-build fan-out was created.
fn resolve_worker_backfill_operation(
    origin: &BackfillOrigin,
    operation: &BackfillSpec,
    worker_rrd_command_override: Option<String>,
) -> BackfillSpec {
    match (origin, operation) {
        (
            BackfillOrigin::Manual,
            BackfillSpec::Rrd {
                scope,
                rrd_export_command_override: None,
            },
        ) => BackfillSpec::Rrd {
            scope: scope.clone(),
            rrd_export_command_override: worker_rrd_command_override,
        },
        _ => operation.clone(),
    }
}

fn backfill_completion_result(
    completion: &BackfillCompletion,
) -> Result<serde_json::Value, JobExecutionFailure> {
    serde_json::to_value(completion).map_err(|serialize_error| {
        JobExecutionFailure::transient(format!(
            "cannot serialize the backfill completion: {serialize_error}"
        ))
    })
}

async fn run_backfill_job(
    state: AppState,
    request: JobExecutionRequest,
    reporter: Arc<dyn JobProgressReporter>,
) -> JobRunOutcome {
    let dataset_id = request.dataset.dataset_id.as_str().to_owned();
    let spec: BackfillJobSpec = match serde_json::from_value(request.spec.clone()) {
        Ok(spec) => spec,
        Err(spec_error) => {
            tracing::error!(
                job_id = %request.job_id,
                dataset_id,
                error = %spec_error,
                "backfill spec unreadable by this worker"
            );
            // Transient, not terminal: a spec THIS binary cannot read is a
            // worker/serve version skew (a newer serve admitted a spec shape
            // this worker predates), not a business outcome. Redelivery lets
            // an upgraded worker on the same queue win a later attempt
            // instead of one stale poll permanently failing the job (#195).
            return Err(JobExecutionFailure::transient(format!(
                "unreadable backfill job spec (stale worker binary?): {spec_error}"
            )));
        }
    };
    let (target_status, active_snapshot) =
        backfill_target_status(&state, &request.dataset, &spec.target).await?;
    if target_status == BackfillTargetStatus::Superseded {
        tracing::info!(
            job_id = %request.job_id,
            dataset_id,
            target = ?spec.target,
            "skipping a backfill fenced to a superseded index build"
        );
        let completion = BackfillCompletion::Superseded {
            operation: spec.operation,
            target: spec.target,
        };
        return backfill_completion_result(&completion);
    }

    let dataset = if spec.operation.requires_dataset() {
        match open_backfill_dataset(&spec.dataset_root, &reporter).await {
            Ok(dataset) => Some(dataset),
            Err(open_error) => {
                tracing::error!(job_id = %request.job_id, dataset_id, error = %open_error, "backfill job failed");
                return Err(JobExecutionFailure::business_terminal(open_error));
            }
        }
    } else {
        None
    };
    let index_root_storage = state.index_storage(&request.dataset);
    let execution_operation = resolve_worker_backfill_operation(
        &spec.origin,
        &spec.operation,
        std::env::var(RRD_EXPORT_CMD_ENV_VAR).ok(),
    );
    match pareto_index::execute_backfill(
        &index_root_storage,
        &active_snapshot,
        dataset.as_ref(),
        &execution_operation,
    )
    .await
    {
        Ok(result) => {
            tracing::info!(job_id = %request.job_id, ?result, "backfill finished");
            // Conservative and cheap: metadata/artifact mutations must be
            // visible immediately to a colocated serve path. Other replicas
            // detect the storage revision on their next read.
            state.invalidate_index_cache(&request.dataset).await;
            let (post_run_status, _) =
                backfill_target_status(&state, &request.dataset, &spec.target).await?;
            let completion = if post_run_status == BackfillTargetStatus::Superseded {
                tracing::info!(
                    job_id = %request.job_id,
                    dataset_id,
                    target = ?spec.target,
                    "backfill target was superseded while the operation ran"
                );
                BackfillCompletion::Superseded {
                    operation: spec.operation,
                    target: spec.target,
                }
            } else {
                BackfillCompletion::Completed { result }
            };
            backfill_completion_result(&completion)
        }
        Err(backfill_error) => {
            tracing::error!(
                job_id = %request.job_id,
                dataset_id,
                error = %backfill_error,
                "backfill job failed"
            );
            Err(JobExecutionFailure::business_terminal(format!(
                "backfill failed: {backfill_error}"
            )))
        }
    }
}

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

/// Executes one export delivery into an attempt-specific sibling directory.
/// A complete staged dataset is published with one directory rename, so a
/// cancelled `spawn_blocking` writer can never leave a partial user-visible
/// destination and concurrent retry attempts converge on one complete result.
async fn run_export_job(
    state: AppState,
    request: JobExecutionRequest,
    reporter: Arc<dyn JobProgressReporter>,
) -> JobRunOutcome {
    let export_id = request.job_id.clone();
    let actor = request.actor.clone();
    let spec: ExportJobSpec = match serde_json::from_value(request.spec.clone()) {
        Ok(spec) => spec,
        Err(spec_error) => {
            return Err(fail_export_job(
                &state,
                &request.dataset.scope,
                &export_id,
                &actor,
                format!("unreadable export job spec: {spec_error}"),
            ));
        }
    };
    let export_publication_cancellation_guard = ExportPublicationCancellationGuard::new();
    let control_plane_cancellation_signal = reporter.cancellation_signal();

    // A detached writer may have completed after its async executor was
    // cancelled, or a process may have crashed between writing its completion
    // proof and publishing. Adopt either artifact before doing the work again.
    match recover_completed_export_artifact_async(
        spec.clone(),
        export_id.clone(),
        export_publication_cancellation_guard.publication_permission(),
        control_plane_cancellation_signal.clone(),
        Arc::clone(&reporter),
    )
    .await
    {
        Ok(Ok(Some(recovered_report))) => {
            tracing::info!(
                export_id,
                "recovering export report from a completed export artifact"
            );
            return finish_export_success(
                &state,
                &request.dataset.scope,
                &export_id,
                &actor,
                recovered_report,
            );
        }
        Ok(Ok(None)) => {}
        Ok(Err(ExportAttemptFailure::BusinessTerminal(error_message))) => {
            return Err(fail_export_job(
                &state,
                &request.dataset.scope,
                &export_id,
                &actor,
                error_message,
            ));
        }
        Ok(Err(ExportAttemptFailure::Transient(error_message))) => {
            return Err(retry_export_job(&export_id, error_message));
        }
        Ok(Err(ExportAttemptFailure::CancelledBeforePublication)) => {
            return Err(retry_export_job(
                &export_id,
                "export was cancelled before atomic publication".to_owned(),
            ));
        }
        Err(join_error) => {
            return Err(retry_export_job(
                &export_id,
                format!("export recovery task failed: {join_error}"),
            ));
        }
    }

    let export_attempt_outcome = execute_export_attempt(
        spec,
        export_id.clone(),
        request.attempt_number.get(),
        export_publication_cancellation_guard.publication_permission(),
        control_plane_cancellation_signal,
        reporter,
    )
    .await;
    finish_export_attempt(
        &state,
        &request.dataset.scope,
        &export_id,
        &actor,
        export_attempt_outcome,
    )
}

fn finish_export_attempt(
    state: &AppState,
    scope: &pareto_api_types::DataScope,
    export_id: &str,
    actor: &str,
    export_attempt_outcome: Result<ExportReportDto, ExportAttemptFailure>,
) -> JobRunOutcome {
    match export_attempt_outcome {
        Ok(report_dto) => {
            tracing::info!(
                export_id = %export_id,
                episodes_written = report_dto.episodes_written,
                frames_written = report_dto.frames_written,
                "export finished"
            );
            finish_export_success(state, scope, export_id, actor, report_dto)
        }
        Err(ExportAttemptFailure::BusinessTerminal(error_message)) => Err(fail_export_job(
            state,
            scope,
            export_id,
            actor,
            error_message,
        )),
        Err(ExportAttemptFailure::Transient(error_message)) => {
            Err(retry_export_job(export_id, error_message))
        }
        Err(ExportAttemptFailure::CancelledBeforePublication) => Err(retry_export_job(
            export_id,
            "export was cancelled before atomic publication".to_owned(),
        )),
    }
}

async fn recover_completed_export_artifact_async(
    spec: ExportJobSpec,
    export_id: String,
    publication_permission: Arc<ExportPublicationFence>,
    control_plane_cancellation_signal: Option<JobCancellationSignal>,
    reporter: Arc<dyn JobProgressReporter>,
) -> Result<Result<Option<ExportReportDto>, ExportAttemptFailure>, tokio::task::JoinError> {
    tokio::task::spawn_blocking(move || {
        let report_dataset_open_progress = |progress| {
            record_export_dataset_open_progress(reporter.as_ref(), progress);
        };
        recover_completed_export_artifact_with_progress(
            &spec,
            &export_id,
            &publication_permission,
            control_plane_cancellation_signal.as_ref(),
            &report_dataset_open_progress,
        )
    })
    .await
}

/// Opens and materializes asynchronously, then confines the CPU-heavy parquet
/// rewrite and video encoding to one attempt-specific blocking task.
async fn execute_export_attempt(
    spec: ExportJobSpec,
    export_id: String,
    attempt_number: u32,
    publication_permission: Arc<ExportPublicationFence>,
    control_plane_cancellation_signal: Option<JobCancellationSignal>,
    reporter: Arc<dyn JobProgressReporter>,
) -> Result<ExportReportDto, ExportAttemptFailure> {
    let dataset_root = PathBuf::from(&spec.dataset_root);
    let destination_path = PathBuf::from(&spec.dest_path);
    let staging_path = export_staging_path(&destination_path, &export_id, attempt_number)
        .map_err(ExportAttemptFailure::BusinessTerminal)?;
    let export_episodes = pareto_lerobot::ExportEpisodes::try_from(spec.episode_indices.clone())
        .map_err(|error| ExportAttemptFailure::BusinessTerminal(error.to_string()))?;
    let (dataset, inputs_materialized) =
        open_and_materialize_export_inputs(&dataset_root, &export_episodes, Arc::clone(&reporter))
            .await?;
    let export_height = spec.height;
    record_export_phase(reporter.as_ref(), "writing_staging_dataset");
    let staging_progress_path = staging_path.clone();
    let blocking_task_reporter = Arc::clone(&reporter);
    let blocking_export_task =
        tokio::task::spawn_blocking(move || -> Result<ExportReportDto, ExportAttemptFailure> {
            prepare_export_staging_directory(&staging_path, &export_id, attempt_number, &spec)?;
            let video_writer = pareto_index::MediaVideoSegmentWriter::new(export_height);
            let report = match export_subset(
                &dataset,
                &export_episodes,
                &staging_path,
                &video_writer,
                inputs_materialized,
            ) {
                Ok(report) => report,
                Err(
                    error @ LerobotError::ExportDestination {
                        problem:
                            ExportDestinationProblem::AlreadyClaimed
                            | ExportDestinationProblem::NotEmpty,
                        ..
                    },
                ) => return Err(classify_export_error(error)),
                Err(error) => {
                    remove_export_staging_directory(&staging_path);
                    return Err(classify_export_error(error));
                }
            };
            record_export_phase(blocking_task_reporter.as_ref(), "syncing_staging_dataset");
            if let Err(sync_error) =
                sync_export_staging_tree(&staging_path, blocking_task_reporter.as_ref())
            {
                remove_export_staging_directory(&staging_path);
                return Err(sync_error);
            }
            record_export_phase(
                blocking_task_reporter.as_ref(),
                "writing_completion_manifest",
            );
            if let Err(manifest_error) =
                write_export_completion_manifest(&staging_path, &export_id, &spec, &report)
            {
                remove_export_staging_directory(&staging_path);
                return Err(manifest_error);
            }
            record_export_phase(blocking_task_reporter.as_ref(), "publishing");
            if let Err(publication_failure) = publish_completed_staging_export_with_progress(
                &staging_path,
                &destination_path,
                &export_id,
                &spec,
                &publication_permission,
                control_plane_cancellation_signal.as_ref(),
                &|progress| {
                    record_export_dataset_open_progress(blocking_task_reporter.as_ref(), progress);
                },
            ) {
                if matches!(
                    &publication_failure,
                    ExportAttemptFailure::CancelledBeforePublication
                ) {
                    remove_export_staging_directory(&staging_path);
                }
                return Err(publication_failure);
            }
            Ok(ExportReportDto {
                episodes_written: report.episodes_written,
                frames_written: report.frames_written,
                dest_path: spec.dest_path,
            })
        });
    observe_export_filesystem_progress(
        reporter,
        "writing_staging_dataset",
        staging_progress_path,
        blocking_export_task,
    )
    .await
    .map_err(|join_error| {
        ExportAttemptFailure::Transient(format!("export task failed: {join_error}"))
    })?
}

async fn open_and_materialize_export_inputs(
    dataset_root: &Path,
    export_episodes: &ExportEpisodes,
    reporter: Arc<dyn JobProgressReporter>,
) -> Result<(Dataset, ExportInputsMaterialized), ExportAttemptFailure> {
    record_export_phase(reporter.as_ref(), "opening_dataset");
    let dataset_open_reporter = Arc::clone(&reporter);
    let dataset = crate::open_registered_dataset_with_progress(dataset_root, move |progress| {
        record_export_dataset_open_progress(dataset_open_reporter.as_ref(), progress);
    })
    .await
    .map_err(classify_export_error)?;
    record_export_phase(reporter.as_ref(), "materializing_inputs");
    let inputs_materialized = if dataset.is_object_store_cached() {
        let materialization_cache_path = dataset.root().to_path_buf();
        observe_export_filesystem_progress(
            Arc::clone(&reporter),
            "materializing_inputs",
            materialization_cache_path,
            dataset.prefetch_export_inputs(export_episodes, dataset.video_keys()),
        )
        .await
    } else {
        dataset
            .prefetch_export_inputs(export_episodes, dataset.video_keys())
            .await
    }
    .map_err(classify_export_error)?;
    Ok((dataset, inputs_materialized))
}

fn record_export_phase(reporter: &dyn JobProgressReporter, phase: &str) {
    reporter.record_progress(serde_json::json!({
        "export": {
            "phase": phase,
        }
    }));
}

fn record_export_dataset_open_progress(
    reporter: &dyn JobProgressReporter,
    progress: DatasetOpenProgress,
) {
    reporter.record_progress(serde_json::json!({
        "export": {
            "phase": "opening_dataset",
            "progress": dataset_open_progress_snapshot(progress),
        }
    }));
}

pub(crate) fn record_job_dataset_open_progress(
    reporter: &dyn JobProgressReporter,
    job_context: &str,
    progress: DatasetOpenProgress,
) {
    reporter.record_progress(serde_json::json!({
        "dataset_open": {
            "job_context": job_context,
            "progress": dataset_open_progress_snapshot(progress),
        }
    }));
}

fn dataset_open_progress_snapshot(progress: DatasetOpenProgress) -> serde_json::Value {
    match progress {
        DatasetOpenProgress::MetadataObjectListingAdvanced { objects_discovered } => {
            serde_json::json!({
                "metadata_stage": "listing_objects",
                "objects_discovered": objects_discovered,
            })
        }
        DatasetOpenProgress::MetadataObjectsListed { total_objects } => serde_json::json!({
            "metadata_stage": "objects_listed",
            "total_objects": total_objects,
        }),
        DatasetOpenProgress::MetadataObjectDownloadAdvanced {
            object_ordinal,
            total_objects,
            bytes_downloaded,
        } => serde_json::json!({
            "metadata_stage": "downloading_object",
            "object_ordinal": object_ordinal,
            "total_objects": total_objects,
            "bytes_downloaded": bytes_downloaded,
        }),
        DatasetOpenProgress::MetadataObjectDownloaded {
            completed_objects,
            total_objects,
        } => serde_json::json!({
            "metadata_stage": "object_downloaded",
            "completed_objects": completed_objects,
            "total_objects": total_objects,
        }),
        DatasetOpenProgress::EpisodeMetadataRowsParsed { rows_parsed } => serde_json::json!({
            "metadata_stage": "episodes_parsed",
            "rows_parsed": rows_parsed,
        }),
        DatasetOpenProgress::EpisodeAnnotationRowsParsed { rows_parsed } => serde_json::json!({
            "metadata_stage": "annotations_parsed",
            "rows_parsed": rows_parsed,
        }),
    }
}

/// Polls an operation's output/cache tree but refreshes liveness only when the
/// observable file count or byte count changes. The interval merely samples;
/// an unchanged tree never generates a synthetic progress edge.
async fn observe_export_filesystem_progress<Operation, Output>(
    reporter: Arc<dyn JobProgressReporter>,
    phase: &'static str,
    observed_path: PathBuf,
    operation: Operation,
) -> Output
where
    Operation: Future<Output = Output>,
{
    let initial_observed_path = observed_path.clone();
    let mut last_progress =
        tokio::task::spawn_blocking(move || export_filesystem_progress(&initial_observed_path))
            .await
            .ok()
            .and_then(Result::ok);
    let mut observation_interval = tokio::time::interval(EXPORT_PROGRESS_OBSERVATION_INTERVAL);
    observation_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // Consume the interval's immediate first tick; the baseline above is not a
    // progress event and the first observation should happen after one period.
    observation_interval.tick().await;
    tokio::pin!(operation);
    loop {
        tokio::select! {
            operation_output = &mut operation => return operation_output,
            _ = observation_interval.tick() => {
                let snapshot_path = observed_path.clone();
                let current_progress = tokio::task::spawn_blocking(move || {
                    export_filesystem_progress(&snapshot_path)
                })
                .await
                .ok()
                .and_then(Result::ok);
                let Some(current_progress) = current_progress else {
                    continue;
                };
                let observable_work_advanced = last_progress.map_or(
                    current_progress != ExportFilesystemProgress::default(),
                    |last_progress| last_progress != current_progress,
                );
                last_progress = Some(current_progress);
                if observable_work_advanced {
                    reporter.record_progress(serde_json::json!({
                        "export": {
                            "phase": phase,
                            "files_observed": current_progress.files_observed,
                            "bytes_observed": current_progress.bytes_observed,
                        }
                    }));
                }
            }
        }
    }
}

fn export_filesystem_progress(root_path: &Path) -> std::io::Result<ExportFilesystemProgress> {
    let root_metadata = match std::fs::symlink_metadata(root_path) {
        Ok(root_metadata) => root_metadata,
        Err(metadata_error) if metadata_error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(ExportFilesystemProgress::default());
        }
        Err(metadata_error) => return Err(metadata_error),
    };
    if root_metadata.is_file() {
        return Ok(ExportFilesystemProgress {
            files_observed: 1,
            bytes_observed: root_metadata.len(),
        });
    }
    if !root_metadata.is_dir() {
        return Ok(ExportFilesystemProgress::default());
    }

    let mut progress = ExportFilesystemProgress::default();
    // walkdir does not follow symlinks by default, matching the
    // symlink_metadata semantics this counter has always had.
    for directory_entry_result in walkdir::WalkDir::new(root_path).min_depth(1) {
        let directory_entry = directory_entry_result?;
        if directory_entry.file_type().is_file() {
            progress.files_observed = progress.files_observed.saturating_add(1);
            progress.bytes_observed = progress
                .bytes_observed
                .saturating_add(directory_entry.metadata()?.len());
        }
    }
    Ok(progress)
}

/// Flushes every staged dataset file before the completion proof is created,
/// then persists child directory entries from the leaves back to the staging
/// root. A proof can therefore never become crash-durable ahead of the data it
/// certifies. This runs only inside the export's blocking task.
fn sync_export_staging_tree(
    staging_path: &Path,
    reporter: &dyn JobProgressReporter,
) -> Result<(), ExportAttemptFailure> {
    let mut visited_directories = Vec::new();
    let mut files_synced = 0_u64;
    let mut bytes_synced = 0_u64;

    for directory_entry_result in walkdir::WalkDir::new(staging_path) {
        let directory_entry = directory_entry_result.map_err(|read_error| {
            ExportAttemptFailure::Transient(format!(
                "cannot inspect the staged export tree under {} before publication: {read_error}",
                staging_path.display()
            ))
        })?;
        let entry_path = directory_entry.path();
        if directory_entry.file_type().is_dir() {
            visited_directories.push(entry_path.to_path_buf());
            continue;
        }
        if !directory_entry.file_type().is_file() {
            return Err(ExportAttemptFailure::BusinessTerminal(format!(
                "staged export entry {} is neither a regular file nor a directory",
                entry_path.display()
            )));
        }
        let entry_metadata = directory_entry.metadata().map_err(|read_error| {
            ExportAttemptFailure::Transient(format!(
                "cannot inspect staged export entry {}: {read_error}",
                entry_path.display()
            ))
        })?;
        std::fs::File::open(entry_path)
            .and_then(|staged_file| staged_file.sync_all())
            .map_err(|sync_error| {
                ExportAttemptFailure::Transient(format!(
                    "cannot sync staged export file {}: {sync_error}",
                    entry_path.display()
                ))
            })?;
        files_synced = files_synced.saturating_add(1);
        bytes_synced = bytes_synced.saturating_add(entry_metadata.len());
        reporter.record_progress(serde_json::json!({
            "export": {
                "phase": "syncing_staging_dataset",
                "files_synced": files_synced,
                "bytes_synced": bytes_synced,
            }
        }));
    }

    // walkdir yields every directory before its children, so the reversed
    // visit order persists directory entries from the leaves back to the root.
    for directory_path in visited_directories.into_iter().rev() {
        sync_export_directory(&directory_path, "persisting the staged export dataset")?;
    }
    Ok(())
}

fn prepare_export_staging_directory(
    staging_path: &Path,
    export_id: &str,
    attempt_number: u32,
    spec: &ExportJobSpec,
) -> Result<(), ExportAttemptFailure> {
    let staging_parent = staging_path.parent().ok_or_else(|| {
        ExportAttemptFailure::BusinessTerminal(format!(
            "export staging path {} has no parent directory",
            staging_path.display()
        ))
    })?;
    std::fs::create_dir_all(staging_parent).map_err(|create_error| {
        ExportAttemptFailure::Transient(format!(
            "cannot create export staging parent {}: {create_error}",
            staging_parent.display()
        ))
    })?;
    match std::fs::create_dir(staging_path) {
        Ok(()) => {}
        Err(create_error) if create_error.kind() == std::io::ErrorKind::AlreadyExists => {
            let existing_ownership = validated_export_staging_ownership(staging_path)
                .map_err(ExportAttemptFailure::Transient)?;
            return match existing_ownership {
                Some(existing_ownership)
                    if existing_ownership.export_id == export_id
                        && existing_ownership.attempt_number == attempt_number
                        && existing_ownership.spec == *spec =>
                {
                    Ok(())
                }
                Some(_) => Err(ExportAttemptFailure::Transient(format!(
                    "export staging path {} belongs to another attempt",
                    staging_path.display()
                ))),
                None => Err(ExportAttemptFailure::Transient(format!(
                    "refusing unowned export staging path {}",
                    staging_path.display()
                ))),
            };
        }
        Err(create_error) => {
            return Err(ExportAttemptFailure::Transient(format!(
                "cannot create export staging directory {}: {create_error}",
                staging_path.display()
            )));
        }
    }

    let ownership_manifest = ExportStagingOwnershipManifest {
        version: EXPORT_STAGING_OWNERSHIP_MANIFEST_VERSION,
        export_id: export_id.to_owned(),
        attempt_number,
        spec: spec.clone(),
    };
    let serialized_manifest = match serde_json::to_vec_pretty(&ownership_manifest) {
        Ok(serialized_manifest) => serialized_manifest,
        Err(serialize_error) => {
            let _ = std::fs::remove_dir(staging_path);
            return Err(ExportAttemptFailure::Transient(format!(
                "cannot serialize export staging ownership manifest: {serialize_error}"
            )));
        }
    };
    let ownership_manifest_path = staging_path.join(EXPORT_STAGING_OWNERSHIP_MANIFEST_FILE_NAME);
    let mut ownership_manifest_file = match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&ownership_manifest_path)
    {
        Ok(ownership_manifest_file) => ownership_manifest_file,
        Err(open_error) if open_error.kind() == std::io::ErrorKind::AlreadyExists => {
            return validated_export_staging_ownership(staging_path)
                .map_err(ExportAttemptFailure::Transient)?
                .filter(|existing_ownership| existing_ownership == &ownership_manifest)
                .map(|_| ())
                .ok_or_else(|| {
                    ExportAttemptFailure::Transient(format!(
                        "export staging ownership manifest {} is not valid for this attempt",
                        ownership_manifest_path.display()
                    ))
                });
        }
        Err(open_error) => {
            let _ = std::fs::remove_dir(staging_path);
            return Err(ExportAttemptFailure::Transient(format!(
                "cannot create export staging ownership manifest {}: {open_error}",
                ownership_manifest_path.display()
            )));
        }
    };
    if let Err(write_error) = ownership_manifest_file
        .write_all(&serialized_manifest)
        .and_then(|()| ownership_manifest_file.sync_all())
    {
        drop(ownership_manifest_file);
        // The directory was created by this call and no dataset writer has run
        // yet. Roll back with non-recursive operations because a partial proof
        // must never authorize `remove_dir_all`.
        let _ = std::fs::remove_file(&ownership_manifest_path);
        let _ = std::fs::remove_dir(staging_path);
        return Err(ExportAttemptFailure::Transient(format!(
            "cannot persist export staging ownership manifest {}: {write_error}",
            ownership_manifest_path.display()
        )));
    }
    drop(ownership_manifest_file);
    sync_export_staging_ownership_directory(staging_path, &ownership_manifest_path)
}

fn sync_export_staging_ownership_directory(
    staging_path: &Path,
    ownership_manifest_path: &Path,
) -> Result<(), ExportAttemptFailure> {
    sync_export_directory(
        staging_path,
        "persisting the export staging ownership proof",
    )
    .inspect_err(|_| {
        let _ = std::fs::remove_file(ownership_manifest_path);
        let _ = std::fs::remove_dir(staging_path);
    })
}

fn validated_export_staging_ownership(
    staging_path: &Path,
) -> Result<Option<ExportStagingOwnershipManifest>, String> {
    match std::fs::symlink_metadata(staging_path) {
        Ok(staging_metadata) if staging_metadata.is_dir() => {}
        Ok(_) => return Ok(None),
        Err(metadata_error) if metadata_error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(None);
        }
        Err(metadata_error) => {
            return Err(format!(
                "cannot inspect export staging path {}: {metadata_error}",
                staging_path.display()
            ));
        }
    }
    let ownership_manifest_path = staging_path.join(EXPORT_STAGING_OWNERSHIP_MANIFEST_FILE_NAME);
    let serialized_manifest = match std::fs::read(&ownership_manifest_path) {
        Ok(serialized_manifest) => serialized_manifest,
        Err(read_error)
            if matches!(
                read_error.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            return Ok(None);
        }
        Err(read_error) => {
            return Err(format!(
                "cannot read export staging ownership manifest {}: {read_error}",
                ownership_manifest_path.display()
            ));
        }
    };
    let ownership_manifest: ExportStagingOwnershipManifest =
        serde_json::from_slice(&serialized_manifest).map_err(|parse_error| {
            format!(
                "cannot parse export staging ownership manifest {}: {parse_error}",
                ownership_manifest_path.display()
            )
        })?;
    if ownership_manifest.version != EXPORT_STAGING_OWNERSHIP_MANIFEST_VERSION {
        return Ok(None);
    }
    let expected_staging_path = export_staging_path(
        Path::new(&ownership_manifest.spec.dest_path),
        &ownership_manifest.export_id,
        ownership_manifest.attempt_number,
    )
    .map_err(|path_error| {
        format!(
            "invalid export staging ownership manifest {}: {path_error}",
            ownership_manifest_path.display()
        )
    })?;
    if expected_staging_path != staging_path {
        return Ok(None);
    }
    Ok(Some(ownership_manifest))
}

fn remove_export_staging_directory(staging_path: &Path) {
    match validated_export_staging_ownership(staging_path) {
        Ok(Some(_)) => {}
        Ok(None) => {
            if staging_path.exists() {
                tracing::warn!(
                    staging_path = %staging_path.display(),
                    "refusing to recursively remove an unowned export staging path"
                );
            }
            return;
        }
        Err(validation_error) => {
            tracing::warn!(
                staging_path = %staging_path.display(),
                error = %validation_error,
                "refusing to recursively remove export staging path with unreadable ownership"
            );
            return;
        }
    }
    if let Err(remove_error) = std::fs::remove_dir_all(staging_path)
        && remove_error.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!(
            staging_path = %staging_path.display(),
            error = %remove_error,
            "failed to remove export staging directory"
        );
    }
}

fn classify_export_error(error: LerobotError) -> ExportAttemptFailure {
    match error {
        LerobotError::Io { .. }
        | LerobotError::Source { .. }
        | LerobotError::NotMaterialized { .. } => {
            ExportAttemptFailure::Transient(error.to_string())
        }
        LerobotError::ExportDestination {
            problem: ExportDestinationProblem::AlreadyClaimed | ExportDestinationProblem::NotEmpty,
            ..
        } => ExportAttemptFailure::Transient(format!(
            "another delivery is still writing this export attempt: {error}"
        )),
        other_error => ExportAttemptFailure::BusinessTerminal(other_error.to_string()),
    }
}

fn export_staging_path(
    destination_path: &Path,
    export_id: &str,
    attempt_number: u32,
) -> Result<PathBuf, String> {
    let destination_parent = export_destination_parent(destination_path).ok_or_else(|| {
        format!(
            "export destination {} has no parent directory",
            destination_path.display()
        )
    })?;
    let staging_file_name = format!(
        "{}{}-attempt-{attempt_number}.partial",
        EXPORT_STAGING_FILE_NAME_PREFIX,
        sanitize_export_id_for_path(export_id)
    );
    Ok(destination_parent.join(staging_file_name))
}

fn export_destination_parent(destination_path: &Path) -> Option<&Path> {
    let destination_parent = destination_path.parent()?;
    if destination_parent.as_os_str().is_empty() {
        Some(Path::new("."))
    } else {
        Some(destination_parent)
    }
}

fn export_destination_entry_exists(destination_path: &Path) -> Result<bool, ExportAttemptFailure> {
    match std::fs::symlink_metadata(destination_path) {
        Ok(_) => Ok(true),
        Err(metadata_error) if metadata_error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(metadata_error) => Err(ExportAttemptFailure::Transient(format!(
            "cannot inspect export destination {}: {metadata_error}",
            destination_path.display()
        ))),
    }
}

fn sanitize_export_id_for_path(export_id: &str) -> String {
    let sanitized_export_id: String = export_id
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '-' | '_') {
                character
            } else {
                '_'
            }
        })
        .collect();
    if sanitized_export_id.is_empty() {
        "unknown".to_owned()
    } else {
        sanitized_export_id
    }
}

#[cfg(test)]
fn recover_completed_export_artifact(
    spec: &ExportJobSpec,
    export_id: &str,
    publication_permission: &Arc<ExportPublicationFence>,
    control_plane_cancellation_signal: Option<&JobCancellationSignal>,
) -> Result<Option<ExportReportDto>, ExportAttemptFailure> {
    recover_completed_export_artifact_with_progress(
        spec,
        export_id,
        publication_permission,
        control_plane_cancellation_signal,
        &|_| {},
    )
}

fn recover_completed_export_artifact_with_progress(
    spec: &ExportJobSpec,
    export_id: &str,
    publication_permission: &Arc<ExportPublicationFence>,
    control_plane_cancellation_signal: Option<&JobCancellationSignal>,
    report_dataset_open_progress: &(dyn Fn(DatasetOpenProgress) + Send + Sync),
) -> Result<Option<ExportReportDto>, ExportAttemptFailure> {
    let destination_path = Path::new(&spec.dest_path);
    let destination_exists = export_destination_entry_exists(destination_path)?;
    let destination_parent = export_destination_parent(destination_path).ok_or_else(|| {
        ExportAttemptFailure::BusinessTerminal(format!(
            "export destination {} has no parent directory",
            destination_path.display()
        ))
    })?;
    if let Some(completed_destination_report) = completed_export_report_from_path_with_progress(
        destination_path,
        spec,
        export_id,
        report_dataset_open_progress,
    )? {
        sync_export_directory(destination_parent, "recovering the published export")?;
        cleanup_stale_export_staging_directories(destination_parent);
        return Ok(Some(completed_destination_report));
    }
    if destination_exists {
        return Err(ExportAttemptFailure::BusinessTerminal(format!(
            "export destination {} exists without this job's exact completion proof",
            destination_path.display()
        )));
    }
    cleanup_stale_export_staging_directories(destination_parent);
    let directory_entries = match std::fs::read_dir(destination_parent) {
        Ok(directory_entries) => directory_entries,
        Err(read_error) if read_error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(read_error) => {
            return Err(ExportAttemptFailure::Transient(format!(
                "cannot inspect export staging directory {}: {read_error}",
                destination_parent.display()
            )));
        }
    };
    let staging_file_name_prefix = format!(
        "{}{}-attempt-",
        EXPORT_STAGING_FILE_NAME_PREFIX,
        sanitize_export_id_for_path(export_id)
    );
    for directory_entry_result in directory_entries {
        let directory_entry = directory_entry_result.map_err(|read_error| {
            ExportAttemptFailure::Transient(format!(
                "cannot inspect an export staging entry in {}: {read_error}",
                destination_parent.display()
            ))
        })?;
        let staging_file_name = directory_entry.file_name();
        let staging_file_name = staging_file_name.to_string_lossy();
        if !staging_file_name.starts_with(&staging_file_name_prefix)
            || !staging_file_name.ends_with(".partial")
        {
            continue;
        }
        let staging_path = directory_entry.path();
        let Some(completed_report) = completed_export_report_from_path_with_progress(
            &staging_path,
            spec,
            export_id,
            report_dataset_open_progress,
        )?
        else {
            remove_export_staging_if_stale(&staging_path);
            continue;
        };
        publish_completed_staging_export_with_progress(
            &staging_path,
            destination_path,
            export_id,
            spec,
            publication_permission,
            control_plane_cancellation_signal,
            report_dataset_open_progress,
        )?;
        return Ok(Some(completed_report));
    }
    Ok(None)
}

fn cleanup_stale_export_staging_directories(destination_parent: &Path) {
    let Ok(directory_entries) = std::fs::read_dir(destination_parent) else {
        return;
    };
    for directory_entry in directory_entries.flatten() {
        let entry_file_name = directory_entry.file_name();
        let entry_file_name = entry_file_name.to_string_lossy();
        if entry_file_name.starts_with(EXPORT_STAGING_FILE_NAME_PREFIX)
            && entry_file_name.ends_with(".partial")
        {
            remove_export_staging_if_stale(&directory_entry.path());
        }
    }
}

fn remove_export_staging_if_stale(staging_path: &Path) {
    let staging_is_stale = std::fs::metadata(staging_path)
        .and_then(|metadata| metadata.modified())
        .and_then(|modified_at| modified_at.elapsed().map_err(std::io::Error::other))
        .is_ok_and(|staging_age| staging_age >= EXPORT_STAGING_STALE_AFTER);
    if staging_is_stale {
        remove_export_staging_directory(staging_path);
    }
}

fn write_export_completion_manifest(
    staging_path: &Path,
    export_id: &str,
    spec: &ExportJobSpec,
    report: &ExportReport,
) -> Result<(), ExportAttemptFailure> {
    let completion_manifest = ExportCompletionManifest {
        version: EXPORT_COMPLETION_MANIFEST_VERSION,
        export_id: export_id.to_owned(),
        spec: spec.clone(),
        episodes_written: report.episodes_written,
        frames_written: report.frames_written,
    };
    let serialized_manifest =
        serde_json::to_vec_pretty(&completion_manifest).map_err(|serialize_error| {
            ExportAttemptFailure::Transient(format!(
                "cannot serialize export completion manifest: {serialize_error}"
            ))
        })?;
    let completion_manifest_path = staging_path.join(EXPORT_COMPLETION_MANIFEST_FILE_NAME);
    // A uniquely named temp file means a temp leaked by a crashed attempt can
    // never collide with (and thereby wedge) a later write; the NamedTempFile
    // unlinks itself on every error path below.
    let mut completion_manifest_temp_file = tempfile::Builder::new()
        .prefix(".pareto-export-complete-")
        .suffix(".json.tmp")
        .tempfile_in(staging_path)
        .map_err(|open_error| {
            ExportAttemptFailure::Transient(format!(
                "cannot create temporary export completion manifest in {}: {open_error}",
                staging_path.display()
            ))
        })?;
    completion_manifest_temp_file
        .write_all(&serialized_manifest)
        .and_then(|()| completion_manifest_temp_file.as_file().sync_all())
        .map_err(|write_error| {
            ExportAttemptFailure::Transient(format!(
                "cannot persist temporary export completion manifest {}: {write_error}",
                completion_manifest_temp_file.path().display()
            ))
        })?;
    completion_manifest_temp_file
        .persist_noclobber(&completion_manifest_path)
        .map_err(|persist_error| {
            ExportAttemptFailure::Transient(format!(
                "cannot atomically publish export completion manifest {}: {persist_error}",
                completion_manifest_path.display()
            ))
        })?;
    sync_export_directory(staging_path, "publishing the export completion proof")?;
    Ok(())
}

#[cfg(test)]
fn publish_completed_staging_export(
    staging_path: &Path,
    destination_path: &Path,
    export_id: &str,
    spec: &ExportJobSpec,
    publication_permission: &Arc<ExportPublicationFence>,
    control_plane_cancellation_signal: Option<&JobCancellationSignal>,
) -> Result<(), ExportAttemptFailure> {
    publish_completed_staging_export_with_progress(
        staging_path,
        destination_path,
        export_id,
        spec,
        publication_permission,
        control_plane_cancellation_signal,
        &|_| {},
    )
}

#[allow(clippy::too_many_arguments)]
fn publish_completed_staging_export_with_progress(
    staging_path: &Path,
    destination_path: &Path,
    export_id: &str,
    spec: &ExportJobSpec,
    publication_permission: &Arc<ExportPublicationFence>,
    control_plane_cancellation_signal: Option<&JobCancellationSignal>,
    report_dataset_open_progress: &(dyn Fn(DatasetOpenProgress) + Send + Sync),
) -> Result<(), ExportAttemptFailure> {
    let initial_rename_error = match rename_staging_export_if_permitted(
        staging_path,
        destination_path,
        publication_permission,
        control_plane_cancellation_signal,
    ) {
        Ok(()) => return Ok(()),
        Err(ExportAttemptFailure::Transient(error_message)) => error_message,
        Err(other_error) => return Err(other_error),
    };

    if completed_export_report_from_path_with_progress(
        destination_path,
        spec,
        export_id,
        report_dataset_open_progress,
    )?
    .is_some()
    {
        let destination_parent = export_destination_parent(destination_path).ok_or_else(|| {
            ExportAttemptFailure::BusinessTerminal(format!(
                "export destination {} has no parent directory",
                destination_path.display()
            ))
        })?;
        sync_export_directory(destination_parent, "recovering export publication")?;
        remove_export_staging_directory(staging_path);
        publication_permission.record_publication_succeeded();
        return Ok(());
    }

    if export_destination_entry_exists(destination_path)? {
        return Err(ExportAttemptFailure::BusinessTerminal(format!(
            "export destination {} became occupied before atomic publication",
            destination_path.display()
        )));
    }
    Err(ExportAttemptFailure::Transient(format!(
        "cannot atomically publish export staging directory {} to {}: {initial_rename_error}",
        staging_path.display(),
        destination_path.display()
    )))
}

fn rename_staging_export_if_permitted(
    staging_path: &Path,
    destination_path: &Path,
    publication_permission: &Arc<ExportPublicationFence>,
    control_plane_cancellation_signal: Option<&JobCancellationSignal>,
) -> Result<(), ExportAttemptFailure> {
    match publication_permission.claim_publication() {
        ExportPublicationClaimOutcome::Cancelled => {
            return Err(ExportAttemptFailure::CancelledBeforePublication);
        }
        ExportPublicationClaimOutcome::AlreadyPublished => return Ok(()),
        ExportPublicationClaimOutcome::AlreadyPublishing => {
            return Err(ExportAttemptFailure::Transient(
                "another task already claimed this export publication fence".to_owned(),
            ));
        }
        ExportPublicationClaimOutcome::Claimed => {}
    }
    let rename_result = if let Some(cancellation_signal) = control_plane_cancellation_signal {
        let Some(rename_result) = cancellation_signal.run_if_not_cancelled(|| {
            durably_rename_export_without_replacing_destination(staging_path, destination_path)
        }) else {
            publication_permission.record_publication_failed();
            return Err(ExportAttemptFailure::CancelledBeforePublication);
        };
        rename_result
    } else {
        durably_rename_export_without_replacing_destination(staging_path, destination_path)
    };
    match rename_result {
        Ok(()) => {
            publication_permission.record_publication_succeeded();
            Ok(())
        }
        Err(rename_error) => {
            publication_permission.record_publication_failed();
            Err(ExportAttemptFailure::Transient(format!(
                "durable publication of {} to {} failed: {rename_error}",
                staging_path.display(),
                destination_path.display()
            )))
        }
    }
}

fn durably_rename_export_without_replacing_destination(
    staging_path: &Path,
    destination_path: &Path,
) -> std::io::Result<()> {
    rename_export_without_replacing_destination(staging_path, destination_path)?;
    let destination_parent = export_destination_parent(destination_path).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "export destination {} has no parent directory",
                destination_path.display()
            ),
        )
    })?;
    sync_directory_entry(destination_parent)
}

fn sync_export_directory(
    directory_path: &Path,
    operation: &str,
) -> Result<(), ExportAttemptFailure> {
    sync_directory_entry(directory_path).map_err(|sync_error| {
        ExportAttemptFailure::Transient(format!(
            "cannot sync directory {} while {operation}: {sync_error}",
            directory_path.display()
        ))
    })
}

#[cfg(unix)]
fn sync_directory_entry(directory_path: &Path) -> std::io::Result<()> {
    std::fs::File::open(directory_path)?.sync_all()
}

#[cfg(windows)]
fn sync_directory_entry(directory_path: &Path) -> std::io::Result<()> {
    use std::os::windows::fs::OpenOptionsExt as _;

    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(directory_path)?
        .sync_all()
}

#[cfg(not(any(unix, windows)))]
fn sync_directory_entry(_directory_path: &Path) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "directory fsync is unavailable on this platform",
    ))
}

#[cfg(any(
    target_os = "android",
    target_os = "ios",
    target_os = "linux",
    target_os = "macos",
    target_os = "redox"
))]
fn rename_export_without_replacing_destination(
    staging_path: &Path,
    destination_path: &Path,
) -> std::io::Result<()> {
    rustix::fs::renameat_with(
        rustix::fs::CWD,
        staging_path,
        rustix::fs::CWD,
        destination_path,
        rustix::fs::RenameFlags::NOREPLACE,
    )
    .map_err(std::io::Error::from)
}

#[cfg(windows)]
fn rename_export_without_replacing_destination(
    staging_path: &Path,
    destination_path: &Path,
) -> std::io::Result<()> {
    // Windows rename already refuses an existing destination.
    std::fs::rename(staging_path, destination_path)
}

#[cfg(not(any(
    target_os = "android",
    target_os = "ios",
    target_os = "linux",
    target_os = "macos",
    target_os = "redox",
    windows
)))]
fn rename_export_without_replacing_destination(
    _staging_path: &Path,
    _destination_path: &Path,
) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "atomic no-replace directory publication is unavailable on this platform",
    ))
}

/// Recognizes a destination fully written by this exact export. A readable
/// dataset without the job-specific completion proof is deliberately not
/// adopted: episode count alone cannot distinguish concurrent export specs.
#[cfg(test)]
fn completed_export_report_from_path(
    completed_path: &Path,
    spec: &ExportJobSpec,
    export_id: &str,
) -> Result<Option<ExportReportDto>, ExportAttemptFailure> {
    completed_export_report_from_path_with_progress(completed_path, spec, export_id, &|_| {})
}

fn completed_export_report_from_path_with_progress(
    completed_path: &Path,
    spec: &ExportJobSpec,
    export_id: &str,
    report_dataset_open_progress: &(dyn Fn(DatasetOpenProgress) + Send + Sync),
) -> Result<Option<ExportReportDto>, ExportAttemptFailure> {
    let completion_manifest_path = completed_path.join(EXPORT_COMPLETION_MANIFEST_FILE_NAME);
    let serialized_manifest = match std::fs::read(&completion_manifest_path) {
        Ok(serialized_manifest) => serialized_manifest,
        Err(read_error)
            if matches!(
                read_error.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            return Ok(None);
        }
        Err(read_error) => {
            return Err(ExportAttemptFailure::Transient(format!(
                "cannot read export completion manifest {}: {read_error}",
                completion_manifest_path.display()
            )));
        }
    };
    let completion_manifest: ExportCompletionManifest =
        serde_json::from_slice(&serialized_manifest).map_err(|parse_error| {
            // Completion proofs are atomically renamed from a synced sibling,
            // so a visible malformed proof is durable corruption, not a writer
            // that a retry can wait for.
            ExportAttemptFailure::BusinessTerminal(format!(
                "cannot parse export completion manifest {}: {parse_error}",
                completion_manifest_path.display()
            ))
        })?;
    if completion_manifest.version != EXPORT_COMPLETION_MANIFEST_VERSION
        || completion_manifest.export_id != export_id
        || completion_manifest.spec != *spec
    {
        return Ok(None);
    }
    let Some(completed_report) = completed_export_report_from_dataset_with_progress(
        completed_path,
        spec,
        report_dataset_open_progress,
    )?
    else {
        return Ok(None);
    };
    if completion_manifest.episodes_written != completed_report.episodes_written
        || completion_manifest.frames_written != completed_report.frames_written
    {
        return Ok(None);
    }
    Ok(Some(completed_report))
}

fn completed_export_report_from_dataset_with_progress(
    completed_path: &Path,
    spec: &ExportJobSpec,
    report_dataset_open_progress: &(dyn Fn(DatasetOpenProgress) + Send + Sync),
) -> Result<Option<ExportReportDto>, ExportAttemptFailure> {
    let completed_dataset =
        Dataset::open_with_progress(completed_path, report_dataset_open_progress)
            .map_err(classify_export_error)?;
    let episodes_written = u32::try_from(completed_dataset.episodes().len()).map_err(|_| {
        ExportAttemptFailure::BusinessTerminal(format!(
            "completed export {} has more episodes than u32 can represent",
            completed_path.display()
        ))
    })?;
    if usize::try_from(episodes_written).map_err(|conversion_error| {
        ExportAttemptFailure::BusinessTerminal(format!(
            "cannot validate completed export episode count: {conversion_error}"
        ))
    })? != spec.episode_indices.len()
    {
        return Ok(None);
    }
    let frames_written = completed_dataset
        .episodes()
        .iter()
        .map(|episode| episode.length_frames)
        .try_fold(0_u64, u64::checked_add)
        .ok_or_else(|| {
            ExportAttemptFailure::BusinessTerminal(format!(
                "completed export {} frame count exceeds u64",
                completed_path.display()
            ))
        })?;
    Ok(Some(ExportReportDto {
        episodes_written,
        frames_written,
        dest_path: spec.dest_path.clone(),
    }))
}

/// Emits the terminal export event and shapes the report into the job's
/// terminal result.
fn finish_export_success(
    state: &AppState,
    scope: &pareto_api_types::DataScope,
    export_id: &str,
    actor: &str,
    report: ExportReportDto,
) -> JobRunOutcome {
    let report_snapshot = serde_json::to_value(&report).map_err(|serialize_error| {
        JobExecutionFailure::transient(format!("cannot serialize export report: {serialize_error}"))
    })?;
    state.emit_event(
        scope,
        actor,
        EventBody::ExportFinished {
            export_id: export_id.to_owned(),
        },
    );
    tracing::info!(
        export_id,
        episodes_written = report.episodes_written,
        frames_written = report.frames_written,
        "export success recorded"
    );
    Ok(report_snapshot)
}

/// Folds an export failure into the global event bus and the returned
/// business-terminal failure.
fn fail_export_job(
    state: &AppState,
    scope: &pareto_api_types::DataScope,
    export_id: &str,
    actor: &str,
    error_message: String,
) -> JobExecutionFailure {
    tracing::error!(export_id, error = %error_message, "export failed");
    state.emit_event(
        scope,
        actor,
        EventBody::ExportFailed {
            export_id: export_id.to_owned(),
            error: PUBLIC_EXPORT_FAILURE_MESSAGE.to_owned(),
        },
    );
    JobExecutionFailure::business_terminal(error_message)
}

/// A retryable export failure must not emit the terminal `export_failed`
/// event: Temporal owns the backoff and a later attempt can adopt any complete
/// staged artifact left behind by this one.
fn retry_export_job(export_id: &str, error_message: String) -> JobExecutionFailure {
    tracing::warn!(export_id, error = %error_message, "export attempt will be retried");
    JobExecutionFailure::transient(error_message)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::sync::{Arc, Mutex};

    use pareto_embed::MockEmbedder;
    use pareto_index::{BackfillSpec, EpisodeBackfillScope};
    use pareto_jobs::{
        JobCancellationSignal, JobExecutionRequest, JobProgressReporter, JobSubmission,
        workflow_id_for_submission,
    };

    use crate::WorkerExecutionConfig;
    use crate::backfill::{BackfillIndexTarget, BackfillJobSpec, BackfillOrigin};
    use crate::state::AppState;

    use super::{
        ExportAttemptFailure, ExportJobSpec, ExportPublicationCancellationGuard,
        completed_export_report_from_path, export_filesystem_progress, export_staging_path,
        index_build_failure_is_transient, job_executor, prepare_export_staging_directory,
        publish_completed_staging_export, recover_completed_export_artifact,
        remove_export_staging_directory, resolve_worker_backfill_operation, run_backfill_job,
        write_export_completion_manifest,
    };

    #[test]
    fn completed_export_publication_is_atomic_and_revoked_on_cancellation() {
        let temporary_directory = tempfile::tempdir().expect("tempdir");
        let destination_path = temporary_directory.path().join("published-export");
        let staging_path = temporary_directory.path().join("completed-staging-export");
        std::fs::create_dir(&staging_path).expect("staging directory");
        std::fs::write(staging_path.join("dataset-proof"), b"complete")
            .expect("staged dataset proof");
        let spec = ExportJobSpec {
            dataset_root: temporary_directory
                .path()
                .join("source")
                .to_string_lossy()
                .into_owned(),
            episode_indices: vec![0],
            dest_path: destination_path.to_string_lossy().into_owned(),
            height: 480,
        };
        let publication_guard = ExportPublicationCancellationGuard::new();
        let publication_permission = publication_guard.publication_permission();

        publish_completed_staging_export(
            &staging_path,
            &destination_path,
            "export-atomic",
            &spec,
            &publication_permission,
            None,
        )
        .expect("publish completed staging directory");

        assert!(destination_path.join("dataset-proof").is_file());
        assert!(!staging_path.exists());

        let occupied_destination_path = temporary_directory.path().join("occupied-export");
        std::fs::create_dir(&occupied_destination_path).expect("occupied destination");
        let occupied_staging_path = temporary_directory.path().join("occupied-staging-export");
        std::fs::create_dir(&occupied_staging_path).expect("occupied staging directory");
        std::fs::write(occupied_staging_path.join("dataset-proof"), b"complete")
            .expect("occupied staged dataset proof");
        let occupied_publication_guard = ExportPublicationCancellationGuard::new();
        let occupied_publication_permission = occupied_publication_guard.publication_permission();

        let occupied_destination_failure = publish_completed_staging_export(
            &occupied_staging_path,
            &occupied_destination_path,
            "export-occupied",
            &spec,
            &occupied_publication_permission,
            None,
        )
        .expect_err("publication must never replace an existing destination");

        assert!(matches!(
            occupied_destination_failure,
            ExportAttemptFailure::BusinessTerminal(_)
        ));
        assert!(occupied_destination_path.is_dir());
        assert!(occupied_staging_path.join("dataset-proof").is_file());

        let cancelled_destination_path = temporary_directory.path().join("cancelled-export");
        let cancelled_staging_path = temporary_directory.path().join("cancelled-staging-export");
        std::fs::create_dir(&cancelled_staging_path).expect("cancelled staging directory");
        std::fs::write(cancelled_staging_path.join("dataset-proof"), b"complete")
            .expect("cancelled staged dataset proof");
        let cancelled_publication_guard = ExportPublicationCancellationGuard::new();
        let cancelled_publication_permission = cancelled_publication_guard.publication_permission();
        let control_plane_cancellation_signal = JobCancellationSignal::default();
        control_plane_cancellation_signal.request_cancellation();

        let cancellation_failure = publish_completed_staging_export(
            &cancelled_staging_path,
            &cancelled_destination_path,
            "export-cancelled",
            &spec,
            &cancelled_publication_permission,
            Some(&control_plane_cancellation_signal),
        )
        .expect_err("cancelled publication must be rejected");

        assert!(matches!(
            cancellation_failure,
            ExportAttemptFailure::CancelledBeforePublication
        ));
        assert!(cancelled_staging_path.join("dataset-proof").is_file());
        assert!(!cancelled_destination_path.exists());

        let revoked_destination_path = temporary_directory.path().join("revoked-export");
        let revoked_staging_path = temporary_directory.path().join("revoked-staging-export");
        std::fs::create_dir(&revoked_staging_path).expect("revoked staging directory");
        std::fs::write(revoked_staging_path.join("dataset-proof"), b"complete")
            .expect("revoked staged dataset proof");
        let revoked_publication_guard = ExportPublicationCancellationGuard::new();
        let revoked_publication_permission = revoked_publication_guard.publication_permission();
        drop(revoked_publication_guard);

        let revoked_publication_failure = publish_completed_staging_export(
            &revoked_staging_path,
            &revoked_destination_path,
            "export-revoked",
            &spec,
            &revoked_publication_permission,
            None,
        )
        .expect_err("dropping the cancellation guard must revoke publication");

        assert!(matches!(
            revoked_publication_failure,
            ExportAttemptFailure::CancelledBeforePublication
        ));
        assert!(revoked_staging_path.join("dataset-proof").is_file());
        assert!(!revoked_destination_path.exists());
    }

    #[test]
    fn recursive_export_cleanup_requires_exact_staging_ownership() {
        let temporary_directory = tempfile::tempdir().expect("tempdir");
        let unowned_staging_path = temporary_directory
            .path()
            .join(".pareto-export-user-data.partial");
        std::fs::create_dir(&unowned_staging_path).expect("unowned directory");
        std::fs::write(unowned_staging_path.join("important.txt"), b"keep me")
            .expect("unowned data");

        remove_export_staging_directory(&unowned_staging_path);

        assert!(
            unowned_staging_path.join("important.txt").is_file(),
            "a Pareto-like filename alone must never authorize recursive deletion"
        );

        let destination_path = temporary_directory.path().join("published-export");
        let export_id = "export-owned";
        let attempt_number = 3;
        let spec = ExportJobSpec {
            dataset_root: temporary_directory
                .path()
                .join("source")
                .to_string_lossy()
                .into_owned(),
            episode_indices: vec![4],
            dest_path: destination_path.to_string_lossy().into_owned(),
            height: 480,
        };
        let owned_staging_path = export_staging_path(&destination_path, export_id, attempt_number)
            .expect("staging path");
        prepare_export_staging_directory(&owned_staging_path, export_id, attempt_number, &spec)
            .expect("owned staging directory");
        std::fs::write(owned_staging_path.join("partial-output"), b"safe to remove")
            .expect("owned partial output");

        remove_export_staging_directory(&owned_staging_path);

        assert!(!owned_staging_path.exists());
    }

    #[test]
    fn completion_recovery_distinguishes_absence_mismatch_and_retryable_reads() {
        let temporary_directory = tempfile::tempdir().expect("tempdir");
        let destination_path = temporary_directory.path().join("published-export");
        let spec = ExportJobSpec {
            dataset_root: temporary_directory
                .path()
                .join("source")
                .to_string_lossy()
                .into_owned(),
            episode_indices: vec![0],
            dest_path: destination_path.to_string_lossy().into_owned(),
            height: 480,
        };

        assert!(
            completed_export_report_from_path(&destination_path, &spec, "export-a")
                .expect("a missing manifest is ordinary absence")
                .is_none()
        );

        std::fs::create_dir(&destination_path).expect("destination directory");
        let mismatched_manifest = super::ExportCompletionManifest {
            version: super::EXPORT_COMPLETION_MANIFEST_VERSION,
            export_id: "export-b".to_owned(),
            spec: spec.clone(),
            episodes_written: 1,
            frames_written: 10,
        };
        std::fs::write(
            destination_path.join(super::EXPORT_COMPLETION_MANIFEST_FILE_NAME),
            serde_json::to_vec(&mismatched_manifest).expect("serialize mismatch"),
        )
        .expect("mismatched manifest");
        assert!(
            completed_export_report_from_path(&destination_path, &spec, "export-a")
                .expect("a proof for another export is absence")
                .is_none()
        );

        std::fs::write(
            destination_path.join(super::EXPORT_COMPLETION_MANIFEST_FILE_NAME),
            b"not-json",
        )
        .expect("malformed manifest");
        assert!(matches!(
            completed_export_report_from_path(&destination_path, &spec, "export-a"),
            Err(ExportAttemptFailure::BusinessTerminal(_))
        ));

        let nondirectory_path = temporary_directory.path().join("not-a-directory");
        std::fs::write(&nondirectory_path, b"file").expect("ordinary file");
        assert!(matches!(
            completed_export_report_from_path(&nondirectory_path, &spec, "export-a"),
            Ok(None)
        ));
    }

    #[test]
    fn a_leaked_temporary_manifest_never_blocks_publication() {
        let temporary_directory = tempfile::tempdir().expect("tempdir");
        let staging_path = temporary_directory.path().join("staging");
        std::fs::create_dir(&staging_path).expect("staging directory");
        let destination_path = temporary_directory.path().join("published-export");
        let spec = ExportJobSpec {
            dataset_root: temporary_directory
                .path()
                .join("source")
                .to_string_lossy()
                .into_owned(),
            episode_indices: vec![0],
            dest_path: destination_path.to_string_lossy().into_owned(),
            height: 480,
        };
        let report = pareto_lerobot::ExportReport {
            episodes_written: 1,
            frames_written: 42,
        };
        let leaked_temporary_manifest_path =
            staging_path.join(".pareto-export-complete-leaked.json.tmp");
        std::fs::write(&leaked_temporary_manifest_path, b"partial-json")
            .expect("simulate a crashed attempt's leaked temporary proof write");

        write_export_completion_manifest(&staging_path, "export-a", &spec, &report)
            .expect("a leaked temporary manifest must never block publication");

        let completion_manifest_path =
            staging_path.join(super::EXPORT_COMPLETION_MANIFEST_FILE_NAME);
        let serialized_manifest =
            std::fs::read(&completion_manifest_path).expect("published completion proof");
        let completion_manifest: super::ExportCompletionManifest =
            serde_json::from_slice(&serialized_manifest).expect("complete JSON proof");
        assert_eq!(completion_manifest.export_id, "export-a");
        assert_eq!(completion_manifest.spec, spec);
        assert_eq!(completion_manifest.episodes_written, 1);
        assert_eq!(completion_manifest.frames_written, 42);

        let mut staged_file_names: Vec<String> = std::fs::read_dir(&staging_path)
            .expect("list staging directory")
            .map(|entry| {
                entry
                    .expect("entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        staged_file_names.sort();
        assert_eq!(
            staged_file_names,
            vec![
                ".pareto-export-complete-leaked.json.tmp".to_owned(),
                super::EXPORT_COMPLETION_MANIFEST_FILE_NAME.to_owned(),
            ],
            "the writer's own temp file is persisted away and the leaked \
             sibling stays inert rather than being adopted as the proof"
        );
    }

    #[test]
    fn recovery_rejects_an_existing_destination_without_exact_completion_proof() {
        let temporary_directory = tempfile::tempdir().expect("tempdir");
        let destination_path = temporary_directory.path().join("occupied-export");
        let spec = ExportJobSpec {
            dataset_root: temporary_directory
                .path()
                .join("source-that-must-not-be-opened")
                .to_string_lossy()
                .into_owned(),
            episode_indices: vec![0],
            dest_path: destination_path.to_string_lossy().into_owned(),
            height: 480,
        };
        std::fs::create_dir(&destination_path).expect("occupied destination");
        let publication_guard = ExportPublicationCancellationGuard::new();
        let publication_permission = publication_guard.publication_permission();

        let occupied_failure =
            recover_completed_export_artifact(&spec, "export-a", &publication_permission, None)
                .expect_err("an occupied destination without an exact proof is terminal");
        assert!(matches!(
            occupied_failure,
            ExportAttemptFailure::BusinessTerminal(_)
        ));

        std::fs::remove_dir(&destination_path).expect("remove occupied directory");
        std::fs::write(&destination_path, b"user-owned file").expect("occupied ordinary file");
        let occupied_file_failure =
            recover_completed_export_artifact(&spec, "export-a", &publication_permission, None)
                .expect_err("an ordinary file at the destination is terminal");
        assert!(matches!(
            occupied_file_failure,
            ExportAttemptFailure::BusinessTerminal(_)
        ));

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            std::fs::remove_file(&destination_path).expect("remove occupied file");
            symlink(
                temporary_directory.path().join("missing-target"),
                &destination_path,
            )
            .expect("dangling destination symlink");
            let dangling_symlink_failure =
                recover_completed_export_artifact(&spec, "export-a", &publication_permission, None)
                    .expect_err("a dangling destination symlink is still occupied");
            assert!(matches!(
                dangling_symlink_failure,
                ExportAttemptFailure::BusinessTerminal(_)
            ));
        }
    }

    #[test]
    fn export_filesystem_progress_tracks_real_file_and_byte_changes() {
        let temporary_directory = tempfile::tempdir().expect("tempdir");
        let empty_progress = export_filesystem_progress(temporary_directory.path())
            .expect("snapshot empty directory");
        assert_eq!(empty_progress.files_observed, 0);
        assert_eq!(empty_progress.bytes_observed, 0);

        let nested_directory = temporary_directory.path().join("cache");
        std::fs::create_dir(&nested_directory).expect("cache directory");
        let partial_download = nested_directory.join("video.mp4.partial");
        std::fs::write(&partial_download, b"123").expect("partial download");
        let first_progress = export_filesystem_progress(temporary_directory.path())
            .expect("snapshot partial download");
        assert_eq!(first_progress.files_observed, 1);
        assert_eq!(first_progress.bytes_observed, 3);

        std::fs::write(&partial_download, b"12345678").expect("advanced download");
        let advanced_progress = export_filesystem_progress(temporary_directory.path())
            .expect("snapshot advanced download");
        assert_eq!(advanced_progress.files_observed, 1);
        assert_eq!(advanced_progress.bytes_observed, 8);
        assert_ne!(first_progress, advanced_progress);
    }

    #[test]
    fn index_build_failures_redeliver_recoverable_infrastructure_trouble_only() {
        use pareto_index::GpuDecodeFailureKind;

        let redeliverable_failures = [
            pareto_index::IndexError::GpuDecode {
                detail: "sidecar crashed mid-decode".to_owned(),
                kind: GpuDecodeFailureKind::SidecarUnavailable,
            },
            pareto_index::IndexError::Storage(pareto_storage::StorageError::StreamStalled {
                key: "videos/chunk-000/file-1.mp4".to_owned(),
                attempts: 5,
                last_attempt_bytes: 1024,
            }),
            pareto_index::IndexError::Embed(pareto_embed::EmbedError::Api {
                status: 503,
                message: "gateway restarting".to_owned(),
                retry_after: None,
            }),
        ];
        for redeliverable_failure in redeliverable_failures {
            assert!(
                index_build_failure_is_transient(&redeliverable_failure),
                "{redeliverable_failure}"
            );
        }

        let terminal_failures = [
            pareto_index::IndexError::GpuDecode {
                detail: "422 timestamp beyond duration".to_owned(),
                kind: GpuDecodeFailureKind::RequestRejected,
            },
            pareto_index::IndexError::Embed(pareto_embed::EmbedError::DimensionMismatch {
                expected: 1152,
                got: 768,
            }),
            pareto_index::IndexError::AlreadyExists {
                root: "gs://bucket/index".to_owned(),
            },
        ];
        for terminal_failure in terminal_failures {
            assert!(
                !index_build_failure_is_transient(&terminal_failure),
                "{terminal_failure}"
            );
        }
    }

    /// Collects every progress snapshot one delivery hands to the control
    /// plane, so tests can assert on the reported stream.
    struct CollectingReporter(Mutex<Vec<serde_json::Value>>);

    impl CollectingReporter {
        fn new() -> Arc<Self> {
            Arc::new(Self(Mutex::new(Vec::new())))
        }

        fn recorded_snapshots(&self) -> Vec<serde_json::Value> {
            self.0.lock().expect("reporter lock").clone()
        }
    }

    impl JobProgressReporter for CollectingReporter {
        fn record_progress(&self, snapshot: serde_json::Value) {
            self.0.lock().expect("reporter lock").push(snapshot);
        }
    }

    /// The first-attempt delivery of `submission` under its deterministic
    /// workflow id, exactly as the control plane would hand it to the executor.
    fn first_attempt_execution_request(submission: JobSubmission) -> JobExecutionRequest {
        let job_id = workflow_id_for_submission(&submission);
        JobExecutionRequest {
            dataset: submission.dataset,
            job_id,
            run_id: "run-1".to_owned(),
            kind: submission.kind,
            spec: submission.spec,
            actor: submission.actor,
            attempt_number: NonZeroU32::MIN,
            prior_progress: None,
        }
    }

    fn preview_backfill_spec(target: BackfillIndexTarget) -> BackfillJobSpec {
        BackfillJobSpec {
            origin: BackfillOrigin::Ingest {
                source_ingest_job_id: "ingest-folding".to_owned(),
            },
            dataset_root: "/datasets/folding".to_owned(),
            target,
            operation: BackfillSpec::Previews {
                scope: EpisodeBackfillScope::All,
                preview_heights: vec![480],
                preview_crf: 20,
            },
            run_label: None,
        }
    }

    #[test]
    fn manual_rrd_backfill_uses_the_executing_workers_command() {
        let durable_operation = BackfillSpec::Rrd {
            scope: EpisodeBackfillScope::All,
            rrd_export_command_override: None,
        };
        let resolved_operation = resolve_worker_backfill_operation(
            &BackfillOrigin::Manual,
            &durable_operation,
            Some("uv run --project tools/rrd-export rrd-export".to_owned()),
        );

        assert_eq!(
            resolved_operation,
            BackfillSpec::Rrd {
                scope: EpisodeBackfillScope::All,
                rrd_export_command_override: Some(
                    "uv run --project tools/rrd-export rrd-export".to_owned()
                ),
            }
        );
        assert_eq!(
            durable_operation,
            BackfillSpec::Rrd {
                scope: EpisodeBackfillScope::All,
                rrd_export_command_override: None,
            },
            "worker resolution must not mutate the durable request"
        );
    }

    #[tokio::test]
    async fn a_backfill_for_a_superseded_build_succeeds_without_writing() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let state = AppState::with_test_defaults(
            temp_dir.path().to_str().expect("utf-8 state root"),
            Arc::new(MockEmbedder::new()),
        )
        .await
        .expect("open app state");
        let dataset = pareto_api_types::ScopedDatasetId::parse(
            pareto_api_types::DataScope::Public,
            "folding",
        )
        .expect("valid scoped dataset id");
        let request = first_attempt_execution_request(
            preview_backfill_spec(BackfillIndexTarget::PublishedBuild {
                build_dir: "builds/obsolete".to_owned(),
            })
            .to_submission(&dataset, "tester")
            .expect("serialize backfill spec"),
        );

        let terminal_result = run_backfill_job(state, request, CollectingReporter::new())
            .await
            .expect("run backfill job");

        assert_eq!(
            terminal_result,
            serde_json::json!({
                "completion": "superseded",
                "operation": {
                    "artifact": "previews",
                    "scope": {"scope": "all"},
                    "preview_heights": [480],
                    "preview_crf": 20
                },
                "target": {
                    "layout": "published_build",
                    "build_dir": "builds/obsolete",
                },
            })
        );
    }

    #[tokio::test]
    async fn a_backfill_delivery_waits_for_cpu_capacity_before_executing() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let state = AppState::with_test_defaults(
            temp_dir.path().to_str().expect("utf-8 state root"),
            Arc::new(MockEmbedder::new()),
        )
        .await
        .expect("open app state");
        let available_permit_count = state.available_backfill_execution_permits();
        let mut held_permits = Vec::with_capacity(available_permit_count);
        for _ in 0..available_permit_count {
            held_permits.push(state.acquire_backfill_execution_permit().await);
        }
        let executor = job_executor(state.clone(), WorkerExecutionConfig::GpuEmbedding);
        let reporter = CollectingReporter::new();
        let reporter_sink: Arc<dyn JobProgressReporter> = Arc::clone(&reporter) as _;
        let dataset = pareto_api_types::ScopedDatasetId::parse(
            pareto_api_types::DataScope::Public,
            "folding",
        )
        .expect("valid scoped dataset id");
        let request = first_attempt_execution_request(
            preview_backfill_spec(BackfillIndexTarget::PublishedBuild {
                build_dir: "builds/obsolete".to_owned(),
            })
            .to_submission(&dataset, "tester")
            .expect("serialize backfill spec"),
        );
        let execution_task = tokio::spawn(executor(request, reporter_sink));

        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        assert!(
            !execution_task.is_finished(),
            "a backfill delivery must wait on the execution permit"
        );

        drop(held_permits);
        let terminal_result = execution_task
            .await
            .expect("join backfill execution")
            .expect("run backfill job");
        assert_eq!(terminal_result["completion"], "superseded");
        assert!(
            reporter.recorded_snapshots().is_empty(),
            "a superseded backfill reports no intermediate progress"
        );
    }
}
