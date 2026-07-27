//! Temporal adapter: the production [`JobControlPlane`] — a job IS a workflow.
//!
//! Temporal (Cloud or self-hosted) owns delivery, execution state, progress,
//! retries, priority/fairness ordering, and crash recovery. There is no
//! separate job record: the workflow id is the job id
//! ([`pareto_jobs::workflow_id_for_submission`]), the submission rides the
//! workflow input, spec/actor/result/error ride the workflow memo, live
//! progress rides activity heartbeat details, and listing/filtering rides
//! visibility queries over two custom search attributes
//! ([`SEARCH_ATTRIBUTE_JOB_KIND`], [`SEARCH_ATTRIBUTE_DATASET_ID`], which must
//! be registered on the namespace — see `deploy/jobs/README.md`).
//!
//! Everything Temporal-specific stays inside this crate while the Rust SDK is
//! Public Preview:
//!
//! - [`TemporalJobControlPlane`] — the [`JobControlPlane`] port. `start_job`
//!   is one atomic `start_workflow`; deterministic ids make singleton
//!   admission an `AlreadyStarted` outcome.
//! - [`ParetoJobWorkflow`] — deterministic orchestration only: memo the
//!   submission, run the single execution activity, memo its outcome.
//! - [`run_worker`] — polls one class task queue forever, driving the injected
//!   [`JobExecutor`] with heartbeat-reported progress.
//!
//! # Connection configuration
//!
//! [`connect_client`] uses Temporal's standard environment configuration:
//! `TEMPORAL_ADDRESS`, `TEMPORAL_NAMESPACE`, and `TEMPORAL_API_KEY` (or a
//! `~/.config/temporalio/temporal.yaml` profile). Unset, it targets a local
//! `temporal server start-dev` at `localhost:7233`. Temporal Cloud versus
//! self-hosted is therefore connection configuration only.

use std::collections::HashMap;
use std::future::Future;
use std::num::NonZeroU32;
use std::str::FromStr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use futures::{StreamExt, TryStreamExt};
use serde::{Deserialize, Serialize};
use pareto_jobs::{
    FailureRetry, JobCancellationRequestOutcome, JobCancellationSignal, JobControlPlane,
    JobExecutionRequest, JobExecutor, JobKind, JobListFilter, JobProgressReporter, JobStartOutcome,
    JobStatus, JobSubmission, JobView, JobsError, ProjectedJobLifecycle, StagedChunkRange,
    StagedChunkSummary, StagedPlanSummary, StagedStep, StagedStepExecutor, StagedStepRequest,
    WorkerClass, workflow_id_for_submission,
};
use temporalio_client::{
    Client, ClientOptions, Connection, WorkflowCancelOptions, WorkflowDescribeOptions,
    WorkflowGetResultOptions, WorkflowListOptions, WorkflowStartOptions,
    envconfig::LoadClientConfigProfileOptions,
    errors::{WorkflowGetResultError, WorkflowInteractionError, WorkflowStartError},
};
use temporalio_common::Priority;
use temporalio_common::protos::temporal::api::common::v1::{Memo, Payload, RetryPolicy};
use temporalio_common::protos::temporal::api::enums::v1::{
    PendingActivityState, WorkflowExecutionStatus, WorkflowIdReusePolicy,
};
use temporalio_common::protos::temporal::api::workflow::v1::PendingActivityInfo;
use temporalio_common::telemetry::TelemetryOptions;
use temporalio_macros::{activities, workflow, workflow_methods};
use temporalio_sdk::{
    ActivityOptions, Worker, WorkerOptions, WorkflowContext, WorkflowResult,
    activities::{ActivityContext, ActivityError},
};
use temporalio_sdk_core::{CoreRuntime, RuntimeOptions, TunerHolder};

/// Task queue consumed by `pareto worker --class gpu-embedding` (index
/// builds; the warm worker co-located with the embedding stack).
pub const GPU_EMBEDDING_TASK_QUEUE: &str = "pareto-gpu-embedding";
/// Task queue consumed by `pareto worker --class gpu-media` (dataset
/// conversion and preview transcode backfills; preemptible).
pub const GPU_MEDIA_TASK_QUEUE: &str = "pareto-gpu-media";
/// Task queue consumed by `pareto worker --class cpu` (acquisition, export,
/// non-transcode backfills; preemptible).
pub const CPU_TASK_QUEUE: &str = "pareto-cpu";

/// Custom Keyword search attribute holding the job kind; must be registered
/// on the namespace before deploy.
pub const SEARCH_ATTRIBUTE_JOB_KIND: &str = "ParetoJobKind";
/// Custom Keyword search attribute holding the dataset id; must be registered
/// on the namespace before deploy.
pub const SEARCH_ATTRIBUTE_DATASET_ID: &str = "ParetoDatasetId";

/// Memo field holding the submission spec (JSON), recorded by the workflow's
/// first task.
const MEMO_FIELD_SPEC: &str = "spec";
/// Memo field holding the submitting actor.
const MEMO_FIELD_ACTOR: &str = "actor";
/// Tenant scope of the submission. Absent on pre-tenancy workflows, which
/// project explicitly as public.
const MEMO_FIELD_SCOPE: &str = "scope";
/// Memo field holding the terminal result (JSON), recorded before completion.
const MEMO_FIELD_RESULT: &str = "result";
/// Memo field holding the failure message, recorded before workflow failure.
const MEMO_FIELD_ERROR: &str = "error";
/// Memo field holding a live progress snapshot (JSON). Only the staged
/// workflow writes it (via [`record_staged_progress`]) — a plain job's
/// progress rides its activity heartbeat instead — and job views read it
/// when no pending activity carries heartbeat details.
const MEMO_FIELD_PROGRESS: &str = "progress";
/// The build directory a staged job froze at plan time, memoed so views
/// surface the content-addressed directory instead of deriving one.
const MEMO_FIELD_BUILD_DIR: &str = "build_dir";

/// Upper bound on one legitimate job execution (a full large-dataset ingest
/// runs for hours; this only has to be comfortably above the worst case).
/// Crash detection is the heartbeat timeout, not this.
// COORDINATE: server-core::worker::EXPORT_STAGING_STALE_AFTER must remain
// comfortably longer so stale cleanup cannot remove a live export attempt.
const JOB_START_TO_CLOSE_TIMEOUT: Duration = Duration::from_hours(7 * 24);

/// A worker that stops heartbeating for this long is considered crashed and
/// its job is redelivered elsewhere. The durable resume checkpoint keeps
/// recovery independent of `frames.lance` size, while ten minutes still
/// tolerates bounded blocking decode/checkpoint bursts. Temporal core
/// throttles heartbeat recording to a fraction of this timeout.
const JOB_HEARTBEAT_TIMEOUT: Duration = Duration::from_mins(10);

/// How often the running activity records its latest progress snapshot as a
/// heartbeat (core throttling coalesces these to the cadence above).
const JOB_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(10);

/// Stop claiming liveness after this long without an executor progress edge.
/// Delivery-retry budget per job for TRANSIENT failures and worker crashes.
/// Business failures are non-retryable application errors and never retry.
const JOB_DELIVERY_MAX_ATTEMPTS: i32 = 25;

/// Start-to-close of the staged PLAN step: spec resolution plus one
/// conditional PUT; dataset metadata reads dominate.
const STAGED_PLAN_START_TO_CLOSE: Duration = Duration::from_mins(15);

/// Start-to-close of ONE staged chunk (a few hundred episodes of embedding).
/// A chunk that cannot finish inside this is wedged, not slow — and chunk
/// redelivery is cheap, which is the whole point of chunk-grain retry.
const STAGED_CHUNK_START_TO_CLOSE: Duration = Duration::from_hours(2);

/// Chunk heartbeat timeout: staged steps tick every
/// [`JOB_HEARTBEAT_INTERVAL`] unconditionally, so 90s of silence means a
/// dead process (never a withheld heartbeat — that mechanism is gone).
const STAGED_CHUNK_HEARTBEAT_TIMEOUT: Duration = Duration::from_secs(90);

/// Acquisition chunks all download against ONE shared per-account Hugging
/// Face API quota (fixed 5-minute windows), so in-flight chunk count — not
/// worker throughput — is the resource to bound: with every chunk scheduled
/// at once, in-flight equals fleet size, and a wide fleet can repeatedly
/// saturate the shared quota window.
/// COORDINATE: the in-chunk rate-limit pacing in
/// `crates/acquisition/src/hugging_face.rs` handles the residual bursts this
/// bound lets through.
const ACQUISITION_CHUNK_WAVE_SIZE: usize = 5;

/// How many chunk activities a staged workflow schedules at once for `kind`.
/// `None` schedules every chunk immediately — the class task queue is the
/// scheduler, and worker slots bound actual concurrency.
fn staged_chunk_wave_size(kind: JobKind) -> Option<usize> {
    match kind {
        JobKind::Acquisition => Some(ACQUISITION_CHUNK_WAVE_SIZE),
        _ => None,
    }
}

/// Start-to-close of the staged finalize step: verify + merge + ANN +
/// ordering + seal over the whole dataset, convergent on redelivery.
const STAGED_FINALIZE_START_TO_CLOSE: Duration = Duration::from_hours(12);

/// Heartbeat timeout of the non-chunk staged steps, whose long library
/// calls report progress at coarse grain.
const STAGED_SHARED_STEP_HEARTBEAT_TIMEOUT: Duration = Duration::from_mins(5);

/// Start-to-close of the staged publish step: one CAS on `active.json` plus
/// idempotent backfill submissions.
const STAGED_PUBLISH_START_TO_CLOSE: Duration = Duration::from_mins(15);

/// Slack past the server-computed attempt deadline before the local watchdog
/// abandons a wedged attempt: the server always times the attempt out (and
/// schedules redelivery) first, so the transient failure the watchdog returns
/// is discarded server-side. Its effect is purely local — drop the
/// running-job guard and free the activity slot so a bounded worker can
/// still idle-exit.
const LOCAL_ATTEMPT_DEADLINE_GRACE: Duration = Duration::from_mins(1);

/// Concurrent describe enrichments while listing live jobs.
const LIST_ENRICHMENT_CONCURRENCY: usize = 8;

/// The task queue a worker class polls and its jobs are scheduled on.
#[must_use]
pub const fn task_queue_for_worker_class(worker_class: WorkerClass) -> &'static str {
    match worker_class {
        WorkerClass::GpuEmbedding => GPU_EMBEDDING_TASK_QUEUE,
        WorkerClass::GpuMedia => GPU_MEDIA_TASK_QUEUE,
        WorkerClass::Cpu => CPU_TASK_QUEUE,
    }
}

/// Scheduling priority per job kind: 1 is most urgent, 5 least. Search-enabling
/// and user-requested work (ingest, export) outranks pipeline staging
/// (acquisition, conversion), which outranks deferred-artifact maintenance
/// (backfill). Priority orders queued work; it never preempts running work.
#[must_use]
pub const fn priority_key_for_job_kind(kind: JobKind) -> u32 {
    match kind {
        JobKind::Ingest | JobKind::Export => 2,
        JobKind::Acquisition | JobKind::Conversion => 3,
        JobKind::Backfill => 4,
    }
}

// ---------------------------------------------------------------------------
// Minimum-build fence
// ---------------------------------------------------------------------------

/// Environment variable holding this image's build epoch: the source commit's
/// unix timestamp, baked in as an `ENV` by `deploy/serve/Dockerfile` (the
/// pipeline worker image derives `FROM` it and inherits the value). Unset —
/// a local dev build — reads as 0 = unfenced.
pub const BUILD_EPOCH_ENV_VAR: &str = "PARETO_BUILD_EPOCH";

/// Reads [`BUILD_EPOCH_ENV_VAR`] once at process wiring time; the value is
/// then HANDED to [`TemporalJobControlPlane::new`] and
/// [`TemporalWorkerConfig`] rather than re-read.
#[must_use]
pub fn build_epoch_from_env() -> u64 {
    parse_build_epoch(std::env::var(BUILD_EPOCH_ENV_VAR).ok().as_deref())
}

/// Unset, blank, or garbage all parse to 0 = an unfenced dev build.
fn parse_build_epoch(raw_epoch: Option<&str>) -> u64 {
    raw_epoch
        .map(str::trim)
        .and_then(|trimmed_epoch| trimmed_epoch.parse().ok())
        .unwrap_or(0)
}

/// Why this worker must refuse a delivery fenced above its build; `None`
/// accepts. A minimum of 0 (an unfenced dev submitter, or a pre-fence
/// in-flight payload deserialized through `serde(default)`) never refuses.
/// An UNSTAMPED worker (epoch 0) refusing every fenced job is intended: an
/// unstamped binary cannot prove its freshness, and a dev laptop polling the
/// prod queue SHOULD refuse prod work — relax it here if that ever changes.
///
/// Rollback caveat: redeploying an OLDER image strands jobs the newer serve
/// already stamped — every rotated worker refuses them until the delivery
/// budget exhausts. Escape hatch: set [`BUILD_EPOCH_ENV_VAR`] on the rolled-
/// back worker containers to a value at or above the stranded jobs' minimum
/// (the env overrides the baked image value).
fn stale_worker_build_refusal(
    minimum_worker_build_epoch: u64,
    worker_build_epoch: u64,
) -> Option<String> {
    (worker_build_epoch < minimum_worker_build_epoch).then(|| {
        format!(
            "this worker's build epoch {worker_build_epoch} predates the job's minimum \
             {minimum_worker_build_epoch}; refusing transiently so redelivery lands on \
             a rotated worker"
        )
    })
}

fn unix_secs(time: Option<SystemTime>) -> u64 {
    time.and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .unwrap_or_default()
        .as_secs()
}

// ---------------------------------------------------------------------------
// Payload / memo / search-attribute codecs
// ---------------------------------------------------------------------------

/// A `json/plain` payload of `value` (the SDK's default converter encoding).
fn json_payload(value: &serde_json::Value) -> Payload {
    Payload {
        metadata: HashMap::from([("encoding".to_owned(), b"json/plain".to_vec())]),
        data: serde_json::to_vec(value).unwrap_or_default(),
        ..Default::default()
    }
}

/// A Keyword search-attribute payload. SDK 0.5.0 has no typed encoders, so the
/// `type` metadata the server expects is attached by hand.
fn keyword_search_attribute_payload(value: &str) -> Payload {
    Payload {
        metadata: HashMap::from([
            ("encoding".to_owned(), b"json/plain".to_vec()),
            ("type".to_owned(), b"Keyword".to_vec()),
        ]),
        data: serde_json::to_vec(value).unwrap_or_default(),
        ..Default::default()
    }
}

fn decode_json_payload(payload: &Payload) -> Option<serde_json::Value> {
    serde_json::from_slice(&payload.data).ok()
}

fn memo_json_field(memo: Option<&Memo>, field: &str) -> Option<serde_json::Value> {
    memo.and_then(|memo| memo.fields.get(field))
        .and_then(decode_json_payload)
}

fn memo_string_field(memo: Option<&Memo>, field: &str) -> Option<String> {
    match memo_json_field(memo, field) {
        Some(serde_json::Value::String(text)) => Some(text),
        _ => None,
    }
}

fn search_attribute_string(
    search_attributes: Option<
        &temporalio_common::protos::temporal::api::common::v1::SearchAttributes,
    >,
    name: &str,
) -> Option<String> {
    search_attributes
        .and_then(|attributes| attributes.indexed_fields.get(name))
        .and_then(decode_json_payload)
        .and_then(|value| match value {
            serde_json::Value::String(text) => Some(text),
            _ => None,
        })
}

// ---------------------------------------------------------------------------
// Workflow + activity
// ---------------------------------------------------------------------------

/// Workflow input: the accepted submission plus the routing the deterministic
/// workflow needs to schedule its activity.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct JobWorkflowRequest {
    /// The job as accepted at the API boundary.
    pub submission: JobSubmission,
    /// Class task queue the execution activity is scheduled on.
    pub task_queue: String,
    /// Scheduling priority (1 most urgent .. 5 least).
    pub priority_key: u32,
    /// Fair-sharing key so one dataset's job flood cannot monopolize
    /// equal-priority capacity (the dataset id).
    pub fairness_key: String,
    /// No worker built before this epoch may execute this job's activities
    /// (see [`stale_worker_build_refusal`]). The submitting serve process
    /// stamps its own build epoch: serve and worker images are built from the
    /// same commit, so serve's epoch IS the fleet's intended minimum.
    pub minimum_worker_build_epoch: u64,
}

impl JobWorkflowRequest {
    fn for_submission(submission: JobSubmission, minimum_worker_build_epoch: u64) -> Self {
        let task_queue =
            task_queue_for_worker_class(pareto_jobs::worker_class_for_submission(&submission))
                .to_owned();
        let priority_key = priority_key_for_job_kind(submission.kind);
        let fairness_key = submission.dataset.durable_key();
        Self {
            submission,
            task_queue,
            priority_key,
            fairness_key,
            minimum_worker_build_epoch,
        }
    }

    fn temporal_priority(&self) -> Priority {
        Priority {
            priority_key: Some(self.priority_key),
            fairness_key: Some(self.fairness_key.clone()),
            fairness_weight: Some(1.0),
        }
    }
}

/// A spawned Tokio task aborted when dropped. The activities below bind
/// their heartbeat and executor tasks to one, making a live helper task
/// after the activity future resolves unrepresentable: every exit path —
/// including `?` early returns — reclaims both by scope.
struct AbortOnDropTask<TaskOutput>(tokio::task::JoinHandle<TaskOutput>);

impl<TaskOutput: Send + 'static> AbortOnDropTask<TaskOutput> {
    fn spawn(task_future: impl Future<Output = TaskOutput> + Send + 'static) -> Self {
        Self(tokio::spawn(task_future))
    }
}

impl<TaskOutput> Drop for AbortOnDropTask<TaskOutput> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// The instant the local attempt watchdog fires: the server-computed attempt
/// deadline ([`temporalio_sdk::activities::ActivityInfo::deadline`]) plus
/// [`LOCAL_ATTEMPT_DEADLINE_GRACE`]. A `None` deadline yields no watchdog —
/// this crate's activity options always set a start-to-close, so a missing
/// deadline is unreachable in practice, and pending forever there beats
/// inventing a fake bound.
fn local_attempt_deadline(
    server_deadline: Option<SystemTime>,
    grace: Duration,
) -> Option<tokio::time::Instant> {
    server_deadline.map(|server_deadline| {
        let until_watchdog_fires = (server_deadline + grace)
            .duration_since(SystemTime::now())
            .unwrap_or(Duration::ZERO);
        tokio::time::Instant::now() + until_watchdog_fires
    })
}

/// Sleeps until the local attempt watchdog fires; pends forever without one.
async fn sleep_until_local_attempt_deadline(local_deadline: Option<tokio::time::Instant>) {
    match local_deadline {
        Some(deadline_instant) => tokio::time::sleep_until(deadline_instant).await,
        None => std::future::pending().await,
    }
}

/// The transient failure the local attempt watchdog returns. By this instant
/// the server has already timed the attempt out and scheduled its retry, so
/// the completion is discarded server-side; returning frees this worker's
/// activity slot and running-job accounting.
fn local_attempt_deadline_exceeded_error(
    attempt_label: &str,
    server_deadline: Option<SystemTime>,
) -> ActivityError {
    ActivityError::from(anyhow::anyhow!(
        "{attempt_label} attempt outlived its start-to-close deadline \
         (unix {}s plus {}s grace); failing transiently and releasing this \
         worker for the server's redelivery",
        unix_secs(server_deadline),
        LOCAL_ATTEMPT_DEADLINE_GRACE.as_secs()
    ))
}

/// Activity implementation wrapping the injected executors: the whole-job
/// executor behind [`ParetoJobWorkflow`] and the per-step executor behind
/// [`ParetoStagedJobWorkflow`]. Both are closures the server constructs, so
/// this crate stays pure orchestration.
pub struct JobActivities {
    executor: JobExecutor,
    staged: StagedStepExecutor,
    lifecycle: Arc<WorkerLifecycle>,
    /// This image's build epoch ([`build_epoch_from_env`] at wiring time);
    /// deliveries fenced above it are refused.
    worker_build_epoch: u64,
}

impl JobActivities {
    #[must_use]
    pub fn new(
        executor: JobExecutor,
        staged: StagedStepExecutor,
        lifecycle: Arc<WorkerLifecycle>,
        worker_build_epoch: u64,
    ) -> Self {
        Self {
            executor,
            staged,
            lifecycle,
            worker_build_epoch,
        }
    }

    /// The minimum-build fence both activity entry points run FIRST — before
    /// `on_job_started` and the watchdog machinery — so a refusal never
    /// counts toward `max_jobs` nor resets the idle timer: a stale one-shot
    /// worker still idle-exits while the retryable error migrates the
    /// delivery to a rotated worker.
    fn refuse_if_stale_build(&self, minimum_worker_build_epoch: u64) -> Result<(), ActivityError> {
        match stale_worker_build_refusal(minimum_worker_build_epoch, self.worker_build_epoch) {
            Some(refusal_message) => {
                tracing::warn!(
                    minimum_worker_build_epoch,
                    worker_build_epoch = self.worker_build_epoch,
                    "refusing a delivery fenced above this worker's build"
                );
                Err(anyhow::anyhow!(refusal_message).into())
            }
            None => Ok(()),
        }
    }

    /// Runs one staged step through the injected step executor with the
    /// plain unconditional heartbeat. Staged steps are idempotent-by-marker
    /// with attempt-scoped artifacts: aborting on cancellation strands
    /// unreferenced garbage, never corruption, so no cancellation fence and
    /// no stall watchdog exist here — liveness is heartbeat (dead process),
    /// per-op storage deadlines (wedged RPC), and the step's start-to-close
    /// (wedged compute). The local attempt-deadline arm mirrors that last
    /// bound on the worker itself: the running-job guard and activity slot
    /// must never outlive the server-side attempt, or a wedge that dodges
    /// every cancellation path blocks a bounded worker's idle-exit forever.
    async fn run_staged_step(
        self: &Arc<Self>,
        activity_context: &ActivityContext,
        submission: JobSubmission,
        minimum_worker_build_epoch: u64,
        step: StagedStep,
    ) -> Result<serde_json::Value, ActivityError> {
        self.refuse_if_stale_build(minimum_worker_build_epoch)?;
        let _running_job_guard = self.lifecycle.on_job_started();
        let activity_info = activity_context.info();
        let attempt_number =
            NonZeroU32::new(activity_info.attempt.max(1)).expect("activity attempts start at one");
        let step_request = StagedStepRequest {
            dataset: submission.dataset,
            job_id: activity_info
                .workflow_execution
                .as_ref()
                .map(|execution| execution.workflow_id.clone())
                .unwrap_or_default(),
            run_id: activity_info
                .workflow_execution
                .as_ref()
                .map(|execution| execution.run_id.clone())
                .unwrap_or_default(),
            kind: submission.kind,
            spec: submission.spec,
            actor: submission.actor,
            attempt_number,
            step,
        };
        let server_attempt_deadline = activity_info.deadline;
        let local_watchdog_deadline =
            local_attempt_deadline(server_attempt_deadline, LOCAL_ATTEMPT_DEADLINE_GRACE);

        let progress = StagedStepProgress::default();
        let reporter: Arc<dyn JobProgressReporter> = Arc::new(progress.clone());
        // The heartbeat ticks on its own task for the same reason
        // `execute_job`'s does: steps contain long non-yielding stretches.
        let heartbeat_context = activity_context.clone();
        let heartbeat_progress = progress.clone();
        let _heartbeat_task = AbortOnDropTask::spawn(async move {
            let mut heartbeat_interval = tokio::time::interval(JOB_HEARTBEAT_INTERVAL);
            heartbeat_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                heartbeat_interval.tick().await;
                let details = heartbeat_progress
                    .latest()
                    .map(|snapshot| vec![json_payload(&snapshot)])
                    .unwrap_or_default();
                heartbeat_context.record_heartbeat(details);
            }
        });

        let mut execution_task = AbortOnDropTask::spawn((self.staged)(step_request, reporter));
        let cancellation_context = activity_context.clone();
        let execution_outcome = tokio::select! {
            execution_result = &mut execution_task.0 => {
                execution_result.map_err(|join_error| {
                    ActivityError::from(anyhow::anyhow!(
                        "staged step task failed: {join_error}"
                    ))
                })?
            }
            () = cancellation_context.cancelled() => {
                return Err(ActivityError::Cancelled { details: None });
            }
            () = sleep_until_local_attempt_deadline(local_watchdog_deadline) => {
                return Err(local_attempt_deadline_exceeded_error(
                    "staged step",
                    server_attempt_deadline,
                ));
            }
        };
        match execution_outcome {
            Ok(result) => Ok(result),
            Err(failure) if failure.retry == FailureRetry::BusinessTerminal => {
                Err(ActivityError::Application(Box::new(
                    temporalio_common::error::ApplicationFailure::non_retryable(
                        std::io::Error::other(failure.message),
                    ),
                )))
            }
            Err(transient_failure) => Err(anyhow::anyhow!(
                "transient staged step failure: {}",
                transient_failure.message
            )
            .into()),
        }
    }
}

/// Progress sink of one staged step: the latest snapshot rides the activity
/// heartbeat as pure telemetry (staleness is visible, never lethal).
#[derive(Clone, Default)]
struct StagedStepProgress {
    latest_snapshot: Arc<Mutex<Option<serde_json::Value>>>,
}

impl StagedStepProgress {
    fn latest(&self) -> Option<serde_json::Value> {
        self.latest_snapshot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl JobProgressReporter for StagedStepProgress {
    fn record_progress(&self, snapshot: serde_json::Value) {
        *self
            .latest_snapshot
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(snapshot);
    }
}

/// Input of the staged plan activity.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct StagedPlanStepInput {
    pub submission: JobSubmission,
    /// The workflow request's fence, copied onto each step's payload.
    pub minimum_worker_build_epoch: u64,
}

/// Input of one staged chunk activity.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct StagedChunkStepInput {
    pub submission: JobSubmission,
    pub build_dir: String,
    pub chunk: StagedChunkRange,
    /// See [`StagedPlanStepInput::minimum_worker_build_epoch`].
    pub minimum_worker_build_epoch: u64,
}

/// Input of the staged finalize and publish activities.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct StagedBuildDirStepInput {
    pub submission: JobSubmission,
    pub build_dir: String,
    /// See [`StagedPlanStepInput::minimum_worker_build_epoch`].
    pub minimum_worker_build_epoch: u64,
}

/// Unique id of one chunk delivery: run id + activity attempt. A zombie and
/// its redelivery differ in attempt number; resubmissions differ in run id —
/// attempt-scoped prefixes therefore never collide.
fn staged_attempt_id(activity_context: &ActivityContext) -> String {
    let activity_info = activity_context.info();
    let run_id = activity_info
        .workflow_execution
        .as_ref()
        .map_or("unknown-run", |execution| execution.run_id.as_str());
    format!("{run_id}-a{}", activity_info.attempt.max(1))
}

/// Parses a staged step executor's JSON result into the activity's typed
/// contract; a shape mismatch is a coding error surfaced as terminal.
fn parse_staged_step_result<StepResult: serde::de::DeserializeOwned>(
    value: serde_json::Value,
    expected: &str,
) -> Result<StepResult, ActivityError> {
    serde_json::from_value(value).map_err(|parse_error| {
        ActivityError::Application(Box::new(
            temporalio_common::error::ApplicationFailure::non_retryable(std::io::Error::other(
                format!("staged step returned a malformed {expected}: {parse_error}"),
            )),
        ))
    })
}

/// Progress sink backed by the activity heartbeat: snapshots are stored and
/// the activity's heartbeat tick records the latest one as heartbeat details,
/// where job views read it back. Heartbeats are UNCONDITIONAL — liveness is
/// process death (heartbeat timeout), wedged RPCs (per-op storage
/// deadlines), and wedged compute (start-to-close); executor progress is
/// pure telemetry, never a liveness signal.
struct HeartbeatProgressState {
    latest_snapshot: Arc<Mutex<Option<serde_json::Value>>>,
    cancellation_signal: JobCancellationSignal,
}

impl HeartbeatProgressState {
    fn new() -> Self {
        Self {
            latest_snapshot: Arc::new(Mutex::new(None)),
            cancellation_signal: JobCancellationSignal::default(),
        }
    }

    fn latest_snapshot(&self) -> Option<serde_json::Value> {
        self.latest_snapshot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn request_cancellation(&self) -> JobCancellationRequestOutcome {
        self.cancellation_signal.request_cancellation()
    }
}

impl Clone for HeartbeatProgressState {
    fn clone(&self) -> Self {
        Self {
            latest_snapshot: Arc::clone(&self.latest_snapshot),
            cancellation_signal: self.cancellation_signal.clone(),
        }
    }
}

impl JobProgressReporter for HeartbeatProgressState {
    fn record_progress(&self, snapshot: serde_json::Value) {
        *self
            .latest_snapshot
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(snapshot);
    }

    fn cancellation_signal(&self) -> Option<JobCancellationSignal> {
        Some(self.cancellation_signal.clone())
    }
}

fn log_job_cancellation_fence_outcome(outcome: JobCancellationRequestOutcome) {
    match outcome {
        JobCancellationRequestOutcome::CancellationWon => {}
        JobCancellationRequestOutcome::CancellationAlreadyRequested => {
            tracing::debug!("job cancellation fence was already revoked");
        }
        JobCancellationRequestOutcome::GuardedOperationWon => {
            tracing::info!(
                "guarded job operation won the cancellation fence; aborting without waiting for it"
            );
        }
    }
}

#[activities]
impl JobActivities {
    /// Runs one durable job to its terminal outcome, heartbeating the latest
    /// progress snapshot so a crashed worker's job is redelivered promptly and
    /// live views can read progress.
    ///
    /// Cancellation aborts the executor task so a server-side timeout or
    /// workflow cancellation releases this worker's activity slot. Blocking
    /// OS work already handed to `spawn_blocking` may finish in the background,
    /// so executors must confine such work to attempt-scoped artifacts and
    /// gate any user-visible publication on cancellation (the export executor
    /// uses an atomic staged-directory publication for this reason). The
    /// local attempt-deadline arm backstops cancellation delivery itself: an
    /// attempt that outlives its server-side deadline is abandoned locally
    /// (fence revoked first) so the slot and running-job accounting never
    /// wedge past the start-to-close.
    ///
    /// # Errors
    ///
    /// Business-terminal failures return a NON-RETRYABLE application error
    /// (the workflow fails immediately with the message); transient failures
    /// return a retryable error consumed by the delivery retry policy.
    #[activity]
    pub async fn execute_job(
        self: Arc<Self>,
        activity_context: ActivityContext,
        request: JobWorkflowRequest,
    ) -> Result<serde_json::Value, ActivityError> {
        self.refuse_if_stale_build(request.minimum_worker_build_epoch)?;
        let _running_job_guard = self.lifecycle.on_job_started();
        let activity_info = activity_context.info();
        let attempt_number =
            NonZeroU32::new(activity_info.attempt.max(1)).expect("activity attempts start at one");
        let run_id = activity_info
            .workflow_execution
            .as_ref()
            .map(|execution| execution.run_id.clone())
            .unwrap_or_default();
        let prior_progress = activity_context
            .heartbeat_details()
            .last()
            .and_then(decode_json_payload);

        let heartbeat_progress = HeartbeatProgressState::new();
        let reporter: Arc<dyn JobProgressReporter> = Arc::new(heartbeat_progress.clone());
        let execution_request = JobExecutionRequest {
            dataset: request.submission.dataset.clone(),
            job_id: activity_info
                .workflow_execution
                .as_ref()
                .map(|execution| execution.workflow_id.clone())
                .unwrap_or_default(),
            run_id,
            kind: request.submission.kind,
            spec: request.submission.spec.clone(),
            actor: request.submission.actor.clone(),
            attempt_number,
            prior_progress,
        };
        let server_attempt_deadline = activity_info.deadline;
        let local_watchdog_deadline =
            local_attempt_deadline(server_attempt_deadline, LOCAL_ATTEMPT_DEADLINE_GRACE);

        let execution_future = (self.executor)(execution_request, reporter);
        // The heartbeat MUST tick on its own spawned task: executors contain
        // long non-yielding stretches (multi-GB parquet scans, sync decode),
        // and a same-task `select!` cannot poll its timer while the execution
        // future runs — the server then declares a healthy attempt crashed.
        let heartbeat_context = activity_context.clone();
        let heartbeat_task_progress = heartbeat_progress.clone();
        let _heartbeat_task = AbortOnDropTask::spawn(async move {
            let mut heartbeat_interval = tokio::time::interval(JOB_HEARTBEAT_INTERVAL);
            heartbeat_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                heartbeat_interval.tick().await;
                let details = heartbeat_task_progress
                    .latest_snapshot()
                    .map(|snapshot| vec![json_payload(&snapshot)])
                    .unwrap_or_default();
                heartbeat_context.record_heartbeat(details);
            }
        });
        // Keep the executor in its own Tokio task. Dropping a directly-polled
        // future cannot interrupt a long synchronous poll; aborting a spawned
        // task lets this activity return as soon as the SDK reports
        // cancellation (including NotFound after heartbeat timeout), releasing
        // the worker slot. Executor-owned publication fences keep any detached
        // lower-level blocking work safe to overlap with a redelivery.
        let mut execution_task = AbortOnDropTask::spawn(execution_future);
        let cancellation_context = activity_context.clone();
        let execution_outcome = tokio::select! {
            execution_result = &mut execution_task.0 => {
                execution_result.map_err(|join_error| {
                    ActivityError::from(anyhow::anyhow!(
                        "job executor task failed: {join_error}"
                    ))
                })?
            }
            () = cancellation_context.cancelled() => {
                // Revoke side-effectful publication synchronously before the
                // scope drop aborts the executor task. Tokio task abortion
                // itself is asynchronous, so relying on future Drop alone
                // leaves a rename race.
                log_job_cancellation_fence_outcome(heartbeat_progress.request_cancellation());
                return Err(ActivityError::Cancelled { details: None });
            }
            () = sleep_until_local_attempt_deadline(local_watchdog_deadline) => {
                log_job_cancellation_fence_outcome(heartbeat_progress.request_cancellation());
                return Err(local_attempt_deadline_exceeded_error(
                    "job",
                    server_attempt_deadline,
                ));
            }
        };
        match execution_outcome {
            Ok(result) => Ok(result),
            Err(failure) if failure.retry == FailureRetry::BusinessTerminal => {
                Err(ActivityError::Application(Box::new(
                    temporalio_common::error::ApplicationFailure::non_retryable(
                        std::io::Error::other(failure.message),
                    ),
                )))
            }
            Err(transient_failure) => {
                Err(anyhow::anyhow!("transient job failure: {}", transient_failure.message).into())
            }
        }
    }

    /// Freezes one staged build's plan into its content-addressed directory
    /// and returns the summary the workflow drives the remaining steps from.
    ///
    /// # Errors
    ///
    /// Same taxonomy as [`Self::execute_job`]: business-terminal failures
    /// are non-retryable, transient ones ride the delivery retry policy.
    #[activity]
    pub async fn plan_staged_build(
        self: Arc<Self>,
        activity_context: ActivityContext,
        input: StagedPlanStepInput,
    ) -> Result<StagedPlanSummary, ActivityError> {
        let result = self
            .run_staged_step(
                &activity_context,
                input.submission,
                input.minimum_worker_build_epoch,
                StagedStep::PlanBuild,
            )
            .await?;
        parse_staged_step_result(result, "plan summary")
    }

    /// Builds ONE chunk of a staged build. Idempotent via the chunk's
    /// durable marker; concurrent attempts are safe by attempt-scoped
    /// prefixes (the marker names the winner).
    ///
    /// # Errors
    ///
    /// Same taxonomy as [`Self::execute_job`].
    #[activity]
    pub async fn run_staged_chunk(
        self: Arc<Self>,
        activity_context: ActivityContext,
        input: StagedChunkStepInput,
    ) -> Result<StagedChunkSummary, ActivityError> {
        let step = StagedStep::BuildChunk {
            build_dir: input.build_dir,
            chunk: input.chunk,
            attempt_id: staged_attempt_id(&activity_context),
        };
        let result = self
            .run_staged_step(
                &activity_context,
                input.submission,
                input.minimum_worker_build_epoch,
                step,
            )
            .await?;
        parse_staged_step_result(result, "chunk summary")
    }

    /// Verifies chunk markers, merges the chunk tables, derives the global
    /// artifacts, and seals the manifest LAST. Convergent on redelivery.
    ///
    /// # Errors
    ///
    /// Same taxonomy as [`Self::execute_job`].
    #[activity]
    pub async fn finalize_staged_build(
        self: Arc<Self>,
        activity_context: ActivityContext,
        input: StagedBuildDirStepInput,
    ) -> Result<serde_json::Value, ActivityError> {
        self.run_staged_step(
            &activity_context,
            input.submission,
            input.minimum_worker_build_epoch,
            StagedStep::FinalizeBuild {
                build_dir: input.build_dir,
            },
        )
        .await
    }

    /// CAS-publishes the sealed build as active and starts the follow-up
    /// backfills (idempotent: re-publishing the already-active build is a
    /// no-op success).
    ///
    /// # Errors
    ///
    /// Same taxonomy as [`Self::execute_job`].
    #[activity]
    pub async fn publish_staged_build(
        self: Arc<Self>,
        activity_context: ActivityContext,
        input: StagedBuildDirStepInput,
    ) -> Result<serde_json::Value, ActivityError> {
        self.run_staged_step(
            &activity_context,
            input.submission,
            input.minimum_worker_build_epoch,
            StagedStep::PublishBuild {
                build_dir: input.build_dir,
            },
        )
        .await
    }
}

fn job_activity_options(request: &JobWorkflowRequest) -> ActivityOptions {
    ActivityOptions::with_start_to_close_timeout(JOB_START_TO_CLOSE_TIMEOUT)
        .task_queue(request.task_queue.clone())
        .heartbeat_timeout(JOB_HEARTBEAT_TIMEOUT)
        .retry_policy(RetryPolicy {
            maximum_attempts: JOB_DELIVERY_MAX_ATTEMPTS,
            ..Default::default()
        })
        .priority(request.temporal_priority())
        // Always route through the queue so priority/fairness ordering holds
        // even though the scheduling worker also polls this queue.
        .do_not_eagerly_execute(true)
        .build()
}

/// Options of one staged step activity: the job's class queue and priority
/// with per-step start-to-close/heartbeat sizes (the retry unit is the step,
/// so timeouts bound one step's physics, not a whole job's).
fn staged_step_options(
    request: &JobWorkflowRequest,
    start_to_close: Duration,
    heartbeat_timeout: Duration,
) -> ActivityOptions {
    ActivityOptions::with_start_to_close_timeout(start_to_close)
        .task_queue(request.task_queue.clone())
        .heartbeat_timeout(heartbeat_timeout)
        .retry_policy(RetryPolicy {
            maximum_attempts: JOB_DELIVERY_MAX_ATTEMPTS,
            ..Default::default()
        })
        .priority(request.temporal_priority())
        // Always route through the queue so priority/fairness ordering holds
        // even though the scheduling worker also polls this queue.
        .do_not_eagerly_execute(true)
        .build()
}

/// One durable job. Deterministic orchestration only: memo the submission so
/// views render without history reads, run the execution activity on the
/// job's class queue, memo the outcome, and surface it.
#[workflow]
#[derive(Default)]
pub struct ParetoJobWorkflow;

#[workflow_methods]
impl ParetoJobWorkflow {
    /// # Errors
    ///
    /// Fails when the execution activity reports a business-terminal failure
    /// or exhausts its delivery-retry budget.
    #[run]
    pub async fn run(
        workflow_context: &mut WorkflowContext<Self>,
        request: JobWorkflowRequest,
    ) -> WorkflowResult<serde_json::Value> {
        workflow_context.upsert_memo([
            (
                MEMO_FIELD_SCOPE.to_owned(),
                json_payload(
                    &serde_json::to_value(&request.submission.dataset.scope)
                        .expect("DataScope serializes"),
                ),
            ),
            (
                MEMO_FIELD_SPEC.to_owned(),
                json_payload(&request.submission.spec),
            ),
            (
                MEMO_FIELD_ACTOR.to_owned(),
                json_payload(&serde_json::Value::String(request.submission.actor.clone())),
            ),
        ]);
        let activity_options = job_activity_options(&request);
        // Workflow cancellation is cooperative: race the execution activity
        // against the context's cancellation future so a cancel request
        // closes the workflow as CANCELLED instead of hanging on the activity
        // (whose executor deliberately runs to completion).
        let cancellation = workflow_context.cancelled();
        let activity =
            workflow_context.start_activity(JobActivities::execute_job, request, activity_options);
        futures::pin_mut!(cancellation, activity);
        let activity_outcome = futures::select! {
            _cancel_reason = cancellation => {
                return Err(temporalio_sdk::WorkflowTermination::Cancelled);
            }
            outcome = activity => outcome,
        };
        match activity_outcome {
            Ok(result) => {
                workflow_context
                    .upsert_memo([(MEMO_FIELD_RESULT.to_owned(), json_payload(&result))]);
                Ok(result)
            }
            // Direct activity cancellation also closes the workflow as
            // CANCELLED, not failed (the blanket From impl maps every
            // activity error to Failed).
            Err(activity_failure) if activity_failure.as_cancelled().is_some() => {
                Err(temporalio_sdk::WorkflowTermination::Cancelled)
            }
            Err(activity_failure) => {
                workflow_context.upsert_memo([(
                    MEMO_FIELD_ERROR.to_owned(),
                    json_payload(&serde_json::Value::String(activity_failure_message(
                        &activity_failure,
                    ))),
                )]);
                Err(activity_failure.into())
            }
        }
    }
}

/// Memos `message` as the workflow's error and returns the matching
/// non-retryable workflow failure.
fn job_workflow_failure<WorkflowState>(
    workflow_context: &WorkflowContext<WorkflowState>,
    message: String,
) -> temporalio_sdk::WorkflowTermination {
    workflow_context.upsert_memo([(
        MEMO_FIELD_ERROR.to_owned(),
        json_payload(&serde_json::Value::String(message.clone())),
    )]);
    temporalio_sdk::WorkflowTermination::failed_application(
        temporalio_common::error::ApplicationFailure::non_retryable(std::io::Error::other(message)),
    )
}

// ---------------------------------------------------------------------------
// Staged job workflow
// ---------------------------------------------------------------------------

/// One staged job. A PLAN activity freezes the work into a content-addressed
/// build directory, N chunk activities each build one durable unit (retry
/// unit == work unit), then named finalize/publish activities converge the
/// merged artifacts and CAS-publish. Identical resubmission lands in the
/// same build directory and resumes off its durable chunk markers by
/// construction. Deterministic orchestration only — every effect lives in
/// the injected step executor behind the activities.
#[workflow]
#[derive(Default)]
pub struct ParetoStagedJobWorkflow;

#[workflow_methods]
impl ParetoStagedJobWorkflow {
    /// # Errors
    ///
    /// Fails when the plan step is invalid, any chunk step fails terminally
    /// or exhausts its delivery retries, or finalize/publish fail.
    // One linear stage sequence (plan -> chunks -> finalize -> publish);
    // splitting it would scatter the ordering contract, same as build_index.
    #[allow(clippy::too_many_lines)]
    #[run]
    pub async fn run(
        workflow_context: &mut WorkflowContext<Self>,
        request: JobWorkflowRequest,
    ) -> WorkflowResult<serde_json::Value> {
        // Every context use below is read-only scheduling; a shared reborrow
        // lets concurrent chunk futures record progress as they finish.
        let workflow_context = &*workflow_context;
        workflow_context.upsert_memo([
            (
                MEMO_FIELD_SCOPE.to_owned(),
                json_payload(
                    &serde_json::to_value(&request.submission.dataset.scope)
                        .expect("DataScope serializes"),
                ),
            ),
            (
                MEMO_FIELD_SPEC.to_owned(),
                json_payload(&request.submission.spec),
            ),
            (
                MEMO_FIELD_ACTOR.to_owned(),
                json_payload(&serde_json::Value::String(request.submission.actor.clone())),
            ),
        ]);

        record_staged_progress(
            workflow_context,
            StagedStage::Plan,
            &StagedProgressTotals::default(),
        );
        let plan_summary: StagedPlanSummary = await_staged_step(
            workflow_context,
            "plan step",
            workflow_context.start_activity(
                JobActivities::plan_staged_build,
                StagedPlanStepInput {
                    submission: request.submission.clone(),
                    minimum_worker_build_epoch: request.minimum_worker_build_epoch,
                },
                staged_step_options(
                    &request,
                    STAGED_PLAN_START_TO_CLOSE,
                    STAGED_SHARED_STEP_HEARTBEAT_TIMEOUT,
                ),
            ),
        )
        .await?;

        // Views surface the content-addressed directory from this memo
        // instead of deriving a (job, run)-named one.
        workflow_context.upsert_memo([(
            MEMO_FIELD_BUILD_DIR.to_owned(),
            json_payload(&serde_json::Value::String(plan_summary.build_dir.clone())),
        )]);

        let mut totals = StagedProgressTotals {
            chunks_total: plan_summary.chunks.len(),
            ..StagedProgressTotals::default()
        };
        if plan_summary.already_complete {
            // A sealed manifest already exists: every unit and merge is
            // durable, so skip the chunks — finalize below no-ops on the
            // seal and publish (ingest) re-converges the pointer.
            totals.chunks_done = totals.chunks_total;
            totals.episodes_done = u64::from(plan_summary.total_episodes);
        } else {
            record_staged_progress(workflow_context, StagedStage::ProcessChunks, &totals);
            let progress_totals = std::cell::RefCell::new(totals);
            // Chunks are scheduled in WAVES. For most kinds the wave is every
            // chunk at once: the class task queue is the scheduler (worker
            // slots + priority/fairness bound actual concurrency), and a
            // failed chunk must not stop its siblings — their durable markers
            // make the eventual resubmission cheap. Acquisition bounds the
            // wave instead, because its scarce resource (the shared Hugging
            // Face API quota) sits behind every in-flight chunk at once.
            let chunk_wave_size = staged_chunk_wave_size(request.submission.kind)
                .unwrap_or(plan_summary.chunks.len())
                .max(1);
            let mut chunk_failures: Vec<String> = Vec::new();
            for chunk_wave in plan_summary.chunks.chunks(chunk_wave_size) {
                let chunk_activities: Vec<_> = chunk_wave
                    .iter()
                    .map(|chunk| {
                        let activity = workflow_context.start_activity(
                            JobActivities::run_staged_chunk,
                            StagedChunkStepInput {
                                submission: request.submission.clone(),
                                build_dir: plan_summary.build_dir.clone(),
                                chunk: *chunk,
                                minimum_worker_build_epoch: request.minimum_worker_build_epoch,
                            },
                            staged_step_options(
                                &request,
                                STAGED_CHUNK_START_TO_CLOSE,
                                STAGED_CHUNK_HEARTBEAT_TIMEOUT,
                            ),
                        );
                        let progress_totals = &progress_totals;
                        let chunk_index = chunk.chunk_index;
                        async move {
                            let outcome = activity.await;
                            if let Ok(chunk_summary) = &outcome {
                                let mut running_totals = progress_totals.borrow_mut();
                                running_totals.chunks_done += 1;
                                running_totals.episodes_done += u64::from(chunk_summary.episodes);
                                running_totals.frames_indexed += chunk_summary.frames_indexed;
                                record_staged_progress(
                                    workflow_context,
                                    StagedStage::ProcessChunks,
                                    &running_totals,
                                );
                            }
                            (chunk_index, outcome)
                        }
                    })
                    .collect();
                // Gather with the SDK's replay-safe primitives ONLY (join_all +
                // select!); ordinary combinators interpose their own wakers,
                // which the workflow runtime rejects as nondeterministic.
                let chunk_outcomes = {
                    use futures::FutureExt as _;
                    let all_chunks = temporalio_workflow::join_all(chunk_activities).fuse();
                    let cancellation = workflow_context.cancelled();
                    futures::pin_mut!(cancellation, all_chunks);
                    temporalio_workflow::select! {
                        _cancel_reason = cancellation => {
                            return Err(temporalio_sdk::WorkflowTermination::Cancelled);
                        }
                        outcomes = all_chunks => outcomes,
                    }
                };
                for (chunk_index, chunk_outcome) in chunk_outcomes {
                    match chunk_outcome {
                        Ok(_chunk_summary) => {}
                        Err(chunk_failure) if chunk_failure.as_cancelled().is_some() => {
                            return Err(temporalio_sdk::WorkflowTermination::Cancelled);
                        }
                        Err(chunk_failure) => chunk_failures.push(format!(
                            "chunk {chunk_index}: {}",
                            activity_failure_message(&chunk_failure)
                        )),
                    }
                }
            }
            totals = progress_totals.into_inner();
            if !chunk_failures.is_empty() {
                return Err(job_workflow_failure(
                    workflow_context,
                    format!(
                        "{} of {} chunk step(s) failed: {}",
                        chunk_failures.len(),
                        plan_summary.chunks.len(),
                        chunk_failures.join("; ")
                    ),
                ));
            }
        }

        // Finalize ALWAYS runs: it is convergent, and on an already-sealed
        // build it is a fast no-op that still returns the sealed totals.
        record_staged_progress(workflow_context, StagedStage::Finalize, &totals);
        let finalize_result = await_staged_step(
            workflow_context,
            "finalize step",
            workflow_context.start_activity(
                JobActivities::finalize_staged_build,
                StagedBuildDirStepInput {
                    submission: request.submission.clone(),
                    build_dir: plan_summary.build_dir.clone(),
                    minimum_worker_build_epoch: request.minimum_worker_build_epoch,
                },
                staged_step_options(
                    &request,
                    STAGED_FINALIZE_START_TO_CLOSE,
                    STAGED_SHARED_STEP_HEARTBEAT_TIMEOUT,
                ),
            ),
        )
        .await?;

        // Publish is INGEST-only (CAS the active pointer + backfills); for
        // kinds whose seal is the terminal artifact, finalize's result is
        // the job's result.
        let job_result = if request.submission.kind == JobKind::Ingest {
            record_staged_progress(workflow_context, StagedStage::Publish, &totals);
            await_staged_step(
                workflow_context,
                "publish step",
                workflow_context.start_activity(
                    JobActivities::publish_staged_build,
                    StagedBuildDirStepInput {
                        submission: request.submission.clone(),
                        build_dir: plan_summary.build_dir.clone(),
                        minimum_worker_build_epoch: request.minimum_worker_build_epoch,
                    },
                    staged_step_options(
                        &request,
                        STAGED_PUBLISH_START_TO_CLOSE,
                        STAGED_SHARED_STEP_HEARTBEAT_TIMEOUT,
                    ),
                ),
            )
            .await?
        } else {
            finalize_result
        };

        workflow_context.upsert_memo([(MEMO_FIELD_RESULT.to_owned(), json_payload(&job_result))]);
        Ok(job_result)
    }
}

/// Awaits one staged step activity, racing workflow cancellation. A lost
/// race or a cancelled activity closes the workflow CANCELLED; a failed
/// step memos its error and fails the workflow.
async fn await_staged_step<Output>(
    workflow_context: &WorkflowContext<ParetoStagedJobWorkflow>,
    step_label: &str,
    activity: impl Future<Output = Result<Output, temporalio_sdk::ActivityExecutionError>>,
) -> Result<Output, temporalio_sdk::WorkflowTermination> {
    use futures::FutureExt as _;
    let activity = activity.fuse();
    let cancellation = workflow_context.cancelled();
    futures::pin_mut!(cancellation, activity);
    let outcome = temporalio_workflow::select! {
        _cancel_reason = cancellation => {
            return Err(temporalio_sdk::WorkflowTermination::Cancelled);
        }
        outcome = activity => outcome,
    };
    match outcome {
        Ok(output) => Ok(output),
        Err(step_failure) if step_failure.as_cancelled().is_some() => {
            Err(temporalio_sdk::WorkflowTermination::Cancelled)
        }
        Err(step_failure) => Err(job_workflow_failure(
            workflow_context,
            format!(
                "{step_label} failed: {}",
                activity_failure_message(&step_failure)
            ),
        )),
    }
}

/// The staged workflow's current stage, memoed for job views.
#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum StagedStage {
    Plan,
    ProcessChunks,
    Finalize,
    Publish,
}

/// Aggregate staged progress the workflow memos after each stage transition
/// and chunk completion.
#[derive(Debug, Clone, Copy, Default)]
struct StagedProgressTotals {
    chunks_total: usize,
    chunks_done: usize,
    episodes_done: u64,
    frames_indexed: u64,
}

/// Typed memo payload surfaced through [`JobView`] while a staged workflow is
/// live. The outer `staged` key preserves the public progress shape.
#[derive(Debug, Serialize)]
struct StagedJobProgress {
    staged: StagedJobProgressSnapshot,
}

#[derive(Debug, Serialize)]
struct StagedJobProgressSnapshot {
    stage: StagedStage,
    chunks_total: usize,
    chunks_done: usize,
    episodes_done: u64,
    frames_indexed: u64,
}

/// Upserts the staged workflow's aggregate progress snapshot onto the memo
/// (an opaque channel; views render whatever payload shape they receive).
fn record_staged_progress<WorkflowState>(
    workflow_context: &WorkflowContext<WorkflowState>,
    stage: StagedStage,
    totals: &StagedProgressTotals,
) {
    let progress = serde_json::to_value(StagedJobProgress {
        staged: StagedJobProgressSnapshot {
            stage,
            chunks_total: totals.chunks_total,
            chunks_done: totals.chunks_done,
            episodes_done: totals.episodes_done,
            frames_indexed: totals.frames_indexed,
        },
    })
    .expect("typed staged progress always serializes");
    workflow_context.upsert_memo([(MEMO_FIELD_PROGRESS.to_owned(), json_payload(&progress))]);
}

// ---------------------------------------------------------------------------
// Client + control plane
// ---------------------------------------------------------------------------

/// The most specific human-readable message of a failed activity: the deepest
/// non-empty message in the cause chain (the executor's message), falling back
/// to the generic wrapper text. Pure data traversal — safe in workflow code.
fn activity_failure_message(failure: &temporalio_sdk::ActivityExecutionError) -> String {
    let mut deepest_message = None;
    let mut cause = failure.cause();
    while let Some(error) = cause {
        let cause_message = &error.failure().message;
        if !cause_message.is_empty() {
            deepest_message = Some(cause_message.clone());
        }
        cause = error.cause();
    }
    deepest_message.unwrap_or_else(|| failure.to_string())
}

/// The deepest non-empty message of a proto failure chain.
fn deepest_failure_message(
    failure: &temporalio_common::protos::temporal::api::failure::v1::Failure,
) -> String {
    let mut deepest_message = failure.message.clone();
    let mut cause = failure.cause.as_deref();
    while let Some(nested_failure) = cause {
        if !nested_failure.message.is_empty() {
            deepest_message.clone_from(&nested_failure.message);
        }
        cause = nested_failure.cause.as_deref();
    }
    deepest_message
}

/// Projects a live (visibility-`Running`) workflow's pending-activity proto
/// onto the `Queued`/`Running` lifecycle plus its last-observed-change time.
/// Pure — testable with fabricated protos.
fn running_lifecycle_from_pending_activity(
    pending_activity: Option<&PendingActivityInfo>,
    memo_progress: Option<serde_json::Value>,
    created_at_unix_secs: u64,
) -> (ProjectedJobLifecycle, u64) {
    // A staged workflow between activities has no pending activity of its
    // own; its aggregate progress rides the memo instead of heartbeats.
    let started = pending_activity
        .is_some_and(|activity| activity.state() == PendingActivityState::Started)
        || memo_progress.is_some();
    let attempts = pending_activity.map_or(0, |activity| {
        u32::try_from(activity.attempt.max(0)).unwrap_or(0)
    });
    let progress = pending_activity
        .and_then(|activity| activity.heartbeat_details.as_ref())
        .and_then(|details| details.payloads.last())
        .and_then(decode_json_payload)
        .or(memo_progress);
    // Temporal records why the previous attempt died on the pending activity;
    // surfacing it is the only live view into a retry loop's cause.
    let last_attempt_failure = pending_activity
        .and_then(|activity| activity.last_failure.as_ref())
        .map(deepest_failure_message);
    let updated_at = pending_activity
        .and_then(|activity| activity.last_heartbeat_time)
        .map_or(created_at_unix_secs, |timestamp| {
            u64::try_from(timestamp.seconds.max(0)).unwrap_or_default()
        });
    let lifecycle = if started {
        ProjectedJobLifecycle::Running {
            attempts,
            progress,
            last_attempt_failure,
        }
    } else {
        ProjectedJobLifecycle::Queued
    };
    (lifecycle, updated_at)
}

/// Connects a Temporal client from the standard environment configuration
/// (`TEMPORAL_ADDRESS` / `TEMPORAL_NAMESPACE` / `TEMPORAL_API_KEY`, or a
/// profile file; localhost dev server when unset).
///
/// # Errors
///
/// Returns an error when the configuration cannot be loaded or the server is
/// unreachable.
pub async fn connect_client() -> anyhow::Result<Client> {
    let (connection_options, client_options) =
        ClientOptions::load_from_config(LoadClientConfigProfileOptions::default())
            .map_err(|config_error| anyhow::anyhow!("loading Temporal config: {config_error}"))?;
    let connection = Connection::connect(connection_options)
        .await
        .map_err(|connect_error| anyhow::anyhow!("connecting to Temporal: {connect_error}"))?;
    Client::new(connection, client_options)
        .map_err(|client_error| anyhow::anyhow!("building Temporal client: {client_error}"))
}

/// The production [`JobControlPlane`]: one Temporal workflow per job.
pub struct TemporalJobControlPlane {
    client: Client,
    /// This process's build epoch, stamped onto every submission as the
    /// fleet's minimum worker build (0 = unfenced dev submitter).
    submitting_process_build_epoch: u64,
}

impl TemporalJobControlPlane {
    #[must_use]
    pub fn new(client: Client, submitting_process_build_epoch: u64) -> Self {
        Self {
            client,
            submitting_process_build_epoch,
        }
    }

    /// Builds the visibility query for `filter` (see the module docs for the
    /// search attributes involved). All listed workflow types are jobs: plain
    /// single-execution jobs and staged jobs, plus the retired
    /// `ParetoJobFanoutWorkflow` type, which stays in the query so historical
    /// executions remain visible until visibility retention expires them.
    fn visibility_query(filter: &JobListFilter) -> String {
        use std::fmt::Write;
        let mut query = "WorkflowType IN ('ParetoJobWorkflow', 'ParetoJobFanoutWorkflow', \
                         'ParetoStagedJobWorkflow')"
            .to_owned();
        if let Some(dataset_id) = filter.dataset_selection.dataset_id() {
            let scoped_dataset_id = pareto_api_types::ScopedDatasetId {
                scope: filter.dataset_selection.scope().clone(),
                dataset_id: dataset_id.clone(),
            };
            let escaped_dataset_id = scoped_dataset_id.durable_key().replace('\'', "''");
            let _ = write!(
                query,
                " AND {SEARCH_ATTRIBUTE_DATASET_ID} = '{escaped_dataset_id}'"
            );
        }
        if let Some(kind) = filter.kind {
            let _ = write!(
                query,
                " AND {SEARCH_ATTRIBUTE_JOB_KIND} = '{}'",
                <&str>::from(kind)
            );
        }
        match filter.status {
            // Queued vs Running is distinguished by describe enrichment, not
            // by visibility.
            Some(JobStatus::Queued | JobStatus::Running) => {
                query.push_str(" AND ExecutionStatus = 'Running'");
            }
            Some(JobStatus::Succeeded) => query.push_str(" AND ExecutionStatus = 'Completed'"),
            Some(JobStatus::Failed) => {
                query.push_str(" AND ExecutionStatus IN ('Failed', 'TimedOut')");
            }
            Some(JobStatus::Cancelled) => {
                query.push_str(" AND ExecutionStatus IN ('Canceled', 'Terminated')");
            }
            None => {}
        }
        query
    }

    /// Fetches the failure message of a workflow that closed Failed without a
    /// memo error (a failure outside the activity path, e.g. a workflow-task
    /// failure or start-to-close timeout).
    async fn failure_message_from_result(&self, job_id: &str) -> Option<String> {
        let handle = self
            .client
            .get_workflow_handle::<ParetoJobWorkflow>(job_id.to_owned());
        match handle.get_result(WorkflowGetResultOptions::default()).await {
            Err(WorkflowGetResultError::Failed(failure)) => Some(deepest_failure_message(&failure)),
            Err(WorkflowGetResultError::TimedOut) => Some("job execution timed out".to_owned()),
            _ => None,
        }
    }

    /// Projects one described workflow into a [`JobView`].
    async fn view_from_description(
        &self,
        description: &temporalio_client::WorkflowExecutionDescription,
    ) -> Result<JobView, JobsError> {
        let job_id = description.id().to_owned();
        let memo = description.memo();
        let search_attributes = description.search_attributes();
        let kind = search_attribute_string(search_attributes, SEARCH_ATTRIBUTE_JOB_KIND)
            .and_then(|kind| JobKind::from_str(&kind).ok())
            .unwrap_or_else(|| kind_from_job_id(&job_id));
        let scope = scope_from_memo(memo)?;
        let dataset = scoped_dataset_id_from_search_attributes(&scope, search_attributes, &job_id)?;
        let spec = memo_json_field(memo, MEMO_FIELD_SPEC).unwrap_or(serde_json::Value::Null);
        let actor = memo_string_field(memo, MEMO_FIELD_ACTOR).unwrap_or_default();
        let created_at_unix_secs = unix_secs(description.start_time());

        let (lifecycle, updated_at_unix_secs) = match description.status() {
            WorkflowExecutionStatus::Running => running_lifecycle_from_pending_activity(
                description.raw().pending_activities.first(),
                memo_json_field(memo, MEMO_FIELD_PROGRESS),
                created_at_unix_secs,
            ),
            WorkflowExecutionStatus::Completed => {
                let lifecycle = ProjectedJobLifecycle::Succeeded {
                    attempts: 0,
                    result: memo_json_field(memo, MEMO_FIELD_RESULT),
                };
                (lifecycle, unix_secs(description.close_time()))
            }
            WorkflowExecutionStatus::Failed | WorkflowExecutionStatus::TimedOut => {
                let error = match memo_string_field(memo, MEMO_FIELD_ERROR) {
                    Some(message) => Some(message),
                    None => self.failure_message_from_result(&job_id).await,
                };
                (
                    ProjectedJobLifecycle::Failed { attempts: 0, error },
                    unix_secs(description.close_time()),
                )
            }
            _ => (
                ProjectedJobLifecycle::Cancelled { attempts: 0 },
                unix_secs(description.close_time()),
            ),
        };

        Ok(JobView {
            dataset,
            id: job_id,
            kind,
            spec,
            lifecycle,
            run_id: Some(description.run_id().to_owned()),
            build_dir: memo_string_field(memo, MEMO_FIELD_BUILD_DIR),
            actor,
            created_at_unix_secs,
            updated_at_unix_secs,
        })
    }
}

/// Recovers the kind from the deterministic id prefix — the fallback for a
/// workflow whose search attributes are unexpectedly absent.
fn kind_from_job_id(job_id: &str) -> JobKind {
    if job_id.starts_with("acquisition-") {
        JobKind::Acquisition
    } else if job_id.starts_with("conversion-") {
        JobKind::Conversion
    } else if job_id.starts_with("export-") {
        JobKind::Export
    } else if job_id.starts_with("backfill-") {
        JobKind::Backfill
    } else {
        JobKind::Ingest
    }
}

fn scope_from_memo(memo: Option<&Memo>) -> Result<pareto_api_types::DataScope, JobsError> {
    let Some(serialized_scope) = memo_json_field(memo, MEMO_FIELD_SCOPE) else {
        return Ok(pareto_api_types::DataScope::Public);
    };
    serde_json::from_value(serialized_scope).map_err(|parse_error| {
        JobsError::Backend(format!(
            "job memo contains an invalid data scope: {parse_error}"
        ))
    })
}

fn scoped_dataset_id_from_search_attributes(
    expected_scope: &pareto_api_types::DataScope,
    search_attributes: Option<
        &temporalio_common::protos::temporal::api::common::v1::SearchAttributes,
    >,
    job_id: &str,
) -> Result<pareto_api_types::ScopedDatasetId, JobsError> {
    let durable_dataset_key =
        search_attribute_string(search_attributes, SEARCH_ATTRIBUTE_DATASET_ID).ok_or_else(
            || {
                JobsError::Backend(format!(
                    "job {job_id:?} is missing the {SEARCH_ATTRIBUTE_DATASET_ID} search attribute"
                ))
            },
        )?;
    let scoped_dataset_id = pareto_api_types::ScopedDatasetId::parse_durable_key(
        &durable_dataset_key,
    )
    .map_err(|parse_error| {
        JobsError::Backend(format!(
            "job {job_id:?} has invalid scoped dataset key {durable_dataset_key:?}: \
                     {parse_error}"
        ))
    })?;
    if &scoped_dataset_id.scope != expected_scope {
        return Err(JobsError::Backend(format!(
            "job {job_id:?} has scope {expected_scope:?} but dataset key {durable_dataset_key:?}"
        )));
    }
    Ok(scoped_dataset_id)
}

#[async_trait]
impl JobControlPlane for TemporalJobControlPlane {
    async fn start_job(&self, submission: JobSubmission) -> Result<JobStartOutcome, JobsError> {
        let job_id = workflow_id_for_submission(&submission);
        let request = JobWorkflowRequest::for_submission(
            submission.clone(),
            self.submitting_process_build_epoch,
        );
        // A succeeded backfill for the same identity is never re-executed;
        // every other kind may start a fresh run once the prior one closed.
        let id_reuse_policy = match submission.kind {
            JobKind::Backfill => WorkflowIdReusePolicy::AllowDuplicateFailedOnly,
            _ => WorkflowIdReusePolicy::AllowDuplicate,
        };
        let start_options = WorkflowStartOptions::new(request.task_queue.clone(), job_id.clone())
            .priority(request.temporal_priority())
            .id_reuse_policy(id_reuse_policy)
            .search_attributes(HashMap::from([
                (
                    SEARCH_ATTRIBUTE_JOB_KIND.to_owned(),
                    keyword_search_attribute_payload(<&str>::from(submission.kind)),
                ),
                (
                    SEARCH_ATTRIBUTE_DATASET_ID.to_owned(),
                    keyword_search_attribute_payload(&submission.dataset.durable_key()),
                ),
            ]))
            .build();
        // Ingest, conversion, and acquisition run on the STAGED workflow
        // (chunk-grain durability under a durable plan); every other kind
        // keeps the plain single-execution shape. Same id derivation,
        // options, and view projection either way.
        let start_outcome = match submission.kind {
            JobKind::Ingest | JobKind::Conversion | JobKind::Acquisition => self
                .client
                .start_workflow(ParetoStagedJobWorkflow::run, request, start_options)
                .await
                .map(|_workflow_handle| ()),
            _ => self
                .client
                .start_workflow(ParetoJobWorkflow::run, request, start_options)
                .await
                .map(|_workflow_handle| ()),
        };
        match start_outcome {
            Ok(()) => Ok(JobStartOutcome::Started(job_id)),
            Err(WorkflowStartError::AlreadyStarted { .. }) => Ok(JobStartOutcome::AlreadyExists {
                existing_job_id: job_id,
            }),
            Err(start_error) => Err(JobsError::Backend(format!(
                "starting the job workflow for {job_id:?}: {start_error}"
            ))),
        }
    }

    async fn get_job(&self, id: &str) -> Result<Option<JobView>, JobsError> {
        let handle = self
            .client
            .get_workflow_handle::<ParetoJobWorkflow>(id.to_owned());
        match handle.describe(WorkflowDescribeOptions::default()).await {
            Ok(description) => self.view_from_description(&description).await.map(Some),
            Err(WorkflowInteractionError::NotFound(_)) => Ok(None),
            Err(describe_error) => Err(JobsError::Backend(format!(
                "describing job {id:?}: {describe_error}"
            ))),
        }
    }

    async fn list_jobs(&self, filter: JobListFilter) -> Result<Vec<JobView>, JobsError> {
        let query = Self::visibility_query(&filter);
        let mut executions = self
            .client
            .list_workflows(query, WorkflowListOptions::default());
        let mut live_job_ids = Vec::new();
        let mut views = Vec::new();
        while let Some(execution) = executions.next().await {
            let execution = execution
                .map_err(|list_error| JobsError::Backend(format!("listing jobs: {list_error}")))?;
            if execution.status() == WorkflowExecutionStatus::Running {
                // Queued/Running and live progress need a describe; collect
                // and enrich below with bounded concurrency.
                live_job_ids.push(execution.id().to_owned());
                continue;
            }
            let memo = execution.memo();
            let search_attributes = execution.search_attributes();
            let job_id = execution.id().to_owned();
            let kind = search_attribute_string(search_attributes, SEARCH_ATTRIBUTE_JOB_KIND)
                .and_then(|kind| JobKind::from_str(&kind).ok())
                .unwrap_or_else(|| kind_from_job_id(&job_id));
            let lifecycle = match execution.status() {
                WorkflowExecutionStatus::Completed => ProjectedJobLifecycle::Succeeded {
                    attempts: 0,
                    result: memo_json_field(memo, MEMO_FIELD_RESULT),
                },
                WorkflowExecutionStatus::Failed | WorkflowExecutionStatus::TimedOut => {
                    ProjectedJobLifecycle::Failed {
                        attempts: 0,
                        error: memo_string_field(memo, MEMO_FIELD_ERROR),
                    }
                }
                _ => ProjectedJobLifecycle::Cancelled { attempts: 0 },
            };
            let scope = scope_from_memo(memo)?;
            // Retention can still hold workflows that predate the scoped
            // dataset-id search attribute (legacy `job-{uuid}` runs). They
            // cannot be scope-checked, so they are omitted from the listing
            // (fail-closed) instead of failing the whole list; a direct
            // `get_job` on such an id still errors loudly.
            let dataset = match scoped_dataset_id_from_search_attributes(
                &scope,
                search_attributes,
                &job_id,
            ) {
                Ok(scoped_dataset_id) => scoped_dataset_id,
                Err(unattributable) => {
                    tracing::warn!(
                        job_id,
                        error = %unattributable,
                        "omitting a retained job without a resolvable scoped dataset id"
                    );
                    continue;
                }
            };
            views.push(JobView {
                dataset,
                id: job_id,
                kind,
                spec: memo_json_field(memo, MEMO_FIELD_SPEC).unwrap_or(serde_json::Value::Null),
                lifecycle,
                run_id: Some(execution.run_id().to_owned()),
                build_dir: memo_string_field(memo, MEMO_FIELD_BUILD_DIR),
                actor: memo_string_field(memo, MEMO_FIELD_ACTOR).unwrap_or_default(),
                created_at_unix_secs: unix_secs(execution.start_time()),
                updated_at_unix_secs: unix_secs(
                    execution.close_time().or_else(|| execution.start_time()),
                ),
            });
        }

        let enriched_live_views: Vec<Option<JobView>> = futures::stream::iter(live_job_ids)
            .map(|job_id| async move { self.get_job(&job_id).await })
            .buffer_unordered(LIST_ENRICHMENT_CONCURRENCY)
            .try_collect()
            .await?;
        views.extend(enriched_live_views.into_iter().flatten());
        views.retain(|view| &view.dataset.scope == filter.dataset_selection.scope());

        // Queued vs Running is only known after enrichment.
        if let Some(status) = filter.status {
            views.retain(|view| view.status() == status);
        }
        views.sort_by(|left, right| {
            right
                .created_at_unix_secs
                .cmp(&left.created_at_unix_secs)
                .then_with(|| left.id.cmp(&right.id))
        });
        Ok(views)
    }

    async fn cancel_job(&self, id: &str) -> Result<(), JobsError> {
        let handle = self
            .client
            .get_workflow_handle::<ParetoJobWorkflow>(id.to_owned());
        match handle
            .cancel(
                WorkflowCancelOptions::builder()
                    .reason("cancelled via the pareto jobs API".to_owned())
                    .build(),
            )
            .await
        {
            Ok(()) => Ok(()),
            Err(WorkflowInteractionError::NotFound(_)) => {
                Err(JobsError::JobNotFound(id.to_owned()))
            }
            Err(cancel_error) => Err(JobsError::Backend(format!(
                "cancelling job {id:?}: {cancel_error}"
            ))),
        }
    }
}

// ---------------------------------------------------------------------------
// Task-queue backlog (fleet observability)
// ---------------------------------------------------------------------------

/// Which of a class queue's two task streams to describe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueTaskKind {
    /// Orchestration steps (including stranded finalizations after an
    /// elastic scale-to-zero).
    WorkflowTasks,
    /// Job executions — the signal that scaling decisions read.
    ActivityTasks,
}

/// Server-reported backlog statistics for one class task queue. The server
/// documents `approximate_backlog_count`/`approximate_backlog_age` as
/// reliable inputs for scaling decisions.
#[derive(Debug, Clone)]
pub struct TaskQueueBacklog {
    /// Tasks waiting on the queue right now (approximate).
    pub approximate_backlog_count: u64,
    /// Age of the oldest waiting task.
    pub approximate_backlog_age: Duration,
    /// Tasks added per second, averaged over the trailing ~30s.
    pub tasks_add_rate: f32,
    /// Tasks dispatched per second, averaged over the trailing ~30s.
    pub tasks_dispatch_rate: f32,
    /// Workers currently long-polling this queue and task type.
    pub live_poller_count: usize,
}

/// Reads one class queue's backlog stats via `DescribeTaskQueue` with
/// `report_stats` — the signal `pareto fleet status` renders and a future
/// autoscaler would consume.
///
/// # Errors
///
/// Returns an error when the Temporal call fails; a server that reports no
/// stats yields zeros rather than an error.
pub async fn describe_task_queue_backlog(
    client: &Client,
    worker_class: WorkerClass,
    task_kind: QueueTaskKind,
) -> anyhow::Result<TaskQueueBacklog> {
    use temporalio_client::NamespacedClient;
    use temporalio_common::protos::temporal::api::enums::v1::TaskQueueType;
    use temporalio_common::protos::temporal::api::taskqueue::v1::TaskQueue;
    use temporalio_common::protos::temporal::api::workflowservice::v1::DescribeTaskQueueRequest;

    let task_queue_type = match task_kind {
        QueueTaskKind::WorkflowTasks => TaskQueueType::Workflow,
        QueueTaskKind::ActivityTasks => TaskQueueType::Activity,
    };
    let request = DescribeTaskQueueRequest {
        namespace: client.namespace(),
        task_queue: Some(TaskQueue {
            name: task_queue_for_worker_class(worker_class).to_owned(),
            ..Default::default()
        }),
        task_queue_type: task_queue_type.into(),
        report_stats: true,
        ..Default::default()
    };
    let response = client
        .connection()
        .workflow_service()
        .describe_task_queue(temporalio_client::tonic::Request::new(request))
        .await
        .map_err(|describe_error| {
            anyhow::anyhow!(
                "describing task queue {}: {describe_error}",
                task_queue_for_worker_class(worker_class)
            )
        })?
        .into_inner();
    let stats = response.stats.unwrap_or_default();
    let approximate_backlog_age = stats
        .approximate_backlog_age
        .map(|age| {
            Duration::new(
                u64::try_from(age.seconds).unwrap_or_default(),
                u32::try_from(age.nanos).unwrap_or_default(),
            )
        })
        .unwrap_or_default();
    Ok(TaskQueueBacklog {
        approximate_backlog_count: u64::try_from(stats.approximate_backlog_count)
            .unwrap_or_default(),
        approximate_backlog_age,
        tasks_add_rate: stats.tasks_add_rate,
        tasks_dispatch_rate: stats.tasks_dispatch_rate,
        live_poller_count: response.pollers.len(),
    })
}

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

/// Why a bounded worker initiated its own graceful shutdown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerShutdownReason {
    /// The configured maximum number of jobs has started on this process.
    MaxJobsStarted,
    /// No job has been running for the configured idle duration.
    IdleTimeoutElapsed,
    /// The platform asked the process to stop (SIGTERM or ctrl-c).
    TerminationSignal,
}

/// Optional self-termination bounds for [`run_worker`]. The default runs
/// forever — the long-lived warm worker. Elastic one-shot workers (Google
/// Batch Spot tasks) set one or both so scale-in happens by natural exit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WorkerLifecycleBounds {
    /// Initiate graceful shutdown once this many jobs have STARTED here.
    /// Combined with the activity-slot cap in [`run_worker`], the process
    /// executes exactly at most this many jobs.
    pub max_jobs: Option<NonZeroU32>,
    /// Initiate graceful shutdown after running no job for this long.
    pub idle_timeout: Option<Duration>,
}

/// Point-in-time worker activity used to evaluate the lifecycle bounds.
#[derive(Debug, Clone, Copy)]
struct LifecycleSnapshot {
    started_jobs: u64,
    running_jobs: usize,
    /// When `running_jobs` last dropped to zero (process start initially);
    /// the idle timer measures from here.
    last_became_idle: tokio::time::Instant,
}

/// Observes activity starts/finishes and decides when the configured bounds
/// are reached. Shared between the activity implementation (which reports)
/// and the worker loop (which awaits [`Self::bound_reached`]).
pub struct WorkerLifecycle {
    bounds: WorkerLifecycleBounds,
    snapshot_sender: tokio::sync::watch::Sender<LifecycleSnapshot>,
}

impl WorkerLifecycle {
    #[must_use]
    pub fn new(bounds: WorkerLifecycleBounds) -> Arc<Self> {
        let (snapshot_sender, _) = tokio::sync::watch::channel(LifecycleSnapshot {
            started_jobs: 0,
            running_jobs: 0,
            last_became_idle: tokio::time::Instant::now(),
        });
        Arc::new(Self {
            bounds,
            snapshot_sender,
        })
    }

    /// Records that a job execution began; the returned guard records its end
    /// when dropped (RAII, so every completion path — including panics —
    /// keeps the running count accurate).
    #[must_use]
    pub fn on_job_started(self: &Arc<Self>) -> RunningJobGuard {
        self.snapshot_sender.send_modify(|snapshot| {
            snapshot.started_jobs += 1;
            snapshot.running_jobs += 1;
        });
        RunningJobGuard {
            lifecycle: Arc::clone(self),
        }
    }

    /// Resolves when a configured bound is reached; pends forever when both
    /// bounds are unset (the default long-lived worker).
    pub async fn bound_reached(&self) -> WorkerShutdownReason {
        let mut snapshot_receiver = self.snapshot_sender.subscribe();
        loop {
            let snapshot = *snapshot_receiver.borrow();
            if let Some(max_jobs) = self.bounds.max_jobs
                && snapshot.started_jobs >= u64::from(max_jobs.get())
            {
                return WorkerShutdownReason::MaxJobsStarted;
            }
            match self.bounds.idle_timeout {
                Some(idle_timeout) if snapshot.running_jobs == 0 => {
                    let idle_deadline = snapshot.last_became_idle + idle_timeout;
                    tokio::select! {
                        () = tokio::time::sleep_until(idle_deadline) => {
                            // Re-check against the LATEST state: a job may
                            // have started in the same instant the timer
                            // fired and lost the select race.
                            let latest = *snapshot_receiver.borrow();
                            if latest.running_jobs == 0
                                && latest.last_became_idle == snapshot.last_became_idle
                            {
                                return WorkerShutdownReason::IdleTimeoutElapsed;
                            }
                        }
                        _changed = snapshot_receiver.changed() => {}
                    }
                }
                _ => {
                    if snapshot_receiver.changed().await.is_err() {
                        // The sender lives on `self`; an error is unreachable
                        // while this future is polled. Pend rather than spin.
                        std::future::pending::<()>().await;
                    }
                }
            }
        }
    }
}

/// RAII marker for one running job execution; see
/// [`WorkerLifecycle::on_job_started`].
pub struct RunningJobGuard {
    lifecycle: Arc<WorkerLifecycle>,
}

impl Drop for RunningJobGuard {
    fn drop(&mut self) {
        self.lifecycle.snapshot_sender.send_modify(|snapshot| {
            snapshot.running_jobs = snapshot.running_jobs.saturating_sub(1);
            if snapshot.running_jobs == 0 {
                snapshot.last_became_idle = tokio::time::Instant::now();
            }
        });
    }
}

/// Configuration for [`run_worker`].
pub struct TemporalWorkerConfig {
    /// Class task queue this process polls.
    pub worker_class: WorkerClass,
    /// Maximum jobs this process executes concurrently.
    pub activity_slots: usize,
    /// Optional self-termination bounds (elastic one-shot workers).
    pub lifecycle_bounds: WorkerLifecycleBounds,
    /// When set, the worker serves the SDK's Prometheus metrics (workflow and
    /// activity task outcomes, failures, latencies, slot usage) on this
    /// address at `/metrics`. Emission is Prometheus-native so any scraper
    /// (Google Managed Prometheus today, a self-hosted Prometheus later)
    /// consumes it without code changes. `None` disables the exporter.
    pub metrics_bind_address: Option<std::net::SocketAddr>,
    /// This image's build epoch ([`build_epoch_from_env`]); deliveries whose
    /// [`JobWorkflowRequest::minimum_worker_build_epoch`] exceeds it are
    /// refused transiently. 0 = an unstamped dev build, which refuses EVERY
    /// fenced delivery (see [`stale_worker_build_refusal`]).
    pub worker_build_epoch: u64,
}

/// Default per-process job concurrency for a worker class. The warm embedding
/// class mirrors the in-process backfill concurrency heuristic (half the
/// cores, at least two); the elastic pipeline classes serialize.
#[must_use]
pub fn default_activity_slots(worker_class: WorkerClass) -> usize {
    match worker_class {
        WorkerClass::GpuEmbedding => std::thread::available_parallelism()
            .map_or(2, |available_cores| (available_cores.get() / 2).max(2)),
        // One pipeline job at a time per host: a redelivered attempt of the
        // same job would otherwise race its run-scoped local directory, and
        // two conversions sharing an acquisition would race the materialized
        // sources directory. The elastic classes scale out across VMs, never
        // up within one.
        WorkerClass::GpuMedia | WorkerClass::Cpu => 1,
    }
}

/// Polls the class task queue, driving the injected executor for each
/// delivered job. Runs forever by default; with [`WorkerLifecycleBounds`] set
/// it shuts down gracefully (in-flight jobs finish, then exit `Ok`) when the
/// bound is reached — the elastic one-shot worker model. SIGTERM/ctrl-c take
/// the same graceful path. The executor's outcome is the job's terminal
/// state; a worker crash surfaces via the missed heartbeat so Temporal
/// redelivers elsewhere.
///
/// # Errors
///
/// Returns an error when the Temporal connection or the worker loop fails.
pub async fn run_worker(
    config: TemporalWorkerConfig,
    executor: JobExecutor,
    staged: StagedStepExecutor,
) -> anyhow::Result<()> {
    let task_queue = task_queue_for_worker_class(config.worker_class);
    let activity_slots = bounded_activity_slots(config.activity_slots, config.lifecycle_bounds);
    // The exporter server lives for the whole worker process; holding the
    // handle here keeps its abort handle from dropping mid-run.
    let (telemetry_options, _started_metrics_server) = match config.metrics_bind_address {
        Some(metrics_bind_address) => {
            let started_metrics_server =
                temporalio_common::telemetry::start_prometheus_metric_exporter(
                    temporalio_common::telemetry::PrometheusExporterOptions::builder()
                        .socket_addr(metrics_bind_address)
                        .counters_total_suffix(true)
                        .use_seconds_for_durations(true)
                        .build(),
                )
                .map_err(|exporter_error| {
                    anyhow::anyhow!(
                        "starting the Prometheus metrics exporter on \
                         {metrics_bind_address}: {exporter_error}"
                    )
                })?;
            tracing::info!(
                metrics_address = %started_metrics_server.bound_addr,
                "serving Prometheus worker metrics"
            );
            let telemetry_options = TelemetryOptions::builder()
                .metrics(started_metrics_server.meter.clone()
                    as std::sync::Arc<dyn temporalio_common::telemetry::metrics::CoreMeter>)
                .build();
            (telemetry_options, Some(started_metrics_server))
        }
        None => (TelemetryOptions::builder().build(), None),
    };
    let core_runtime = CoreRuntime::new_assume_tokio(
        RuntimeOptions::builder()
            .telemetry_options(telemetry_options)
            .build()
            .map_err(|options_error| {
                anyhow::anyhow!("building runtime options: {options_error}")
            })?,
    )
    .map_err(|runtime_error| anyhow::anyhow!("starting the Temporal runtime: {runtime_error}"))?;
    let client = connect_client().await?;
    let lifecycle = WorkerLifecycle::new(config.lifecycle_bounds);

    let worker_options = WorkerOptions::new(task_queue)
        .tuner(Arc::new(TunerHolder::fixed_size(
            // Workflow tasks are trivial scheduling steps; keep a few slots so
            // they never queue behind busy activities.
            4,
            activity_slots,
            1,
            1,
        )))
        .register_workflow::<ParetoJobWorkflow>()
        .map_err(|registration_error| {
            anyhow::anyhow!("registering the job workflow: {registration_error}")
        })?
        .register_workflow::<ParetoStagedJobWorkflow>()
        .map_err(|registration_error| {
            anyhow::anyhow!("registering the staged workflow: {registration_error}")
        })?
        .register_activities(JobActivities::new(
            executor,
            staged,
            Arc::clone(&lifecycle),
            config.worker_build_epoch,
        ))
        .build();
    let mut worker = Worker::new(&core_runtime, client.clone(), worker_options)
        .map_err(|worker_error| anyhow::anyhow!("building the Temporal worker: {worker_error}"))?;
    let initiate_worker_shutdown = worker.shutdown_handle();
    tracing::info!(
        task_queue,
        activity_slots,
        lifecycle_bounds = ?config.lifecycle_bounds,
        worker_build_epoch = config.worker_build_epoch,
        "polling Temporal task queue"
    );
    let mut worker_run = Box::pin(worker.run());
    let shutdown_reason = tokio::select! {
        run_result = &mut worker_run => {
            return run_result
                .map_err(|run_error| anyhow::anyhow!("Temporal worker loop failed: {run_error}"));
        }
        reason = lifecycle.bound_reached() => reason,
        () = termination_signal_received() => WorkerShutdownReason::TerminationSignal,
    };
    tracing::info!(
        ?shutdown_reason,
        "initiating graceful Temporal worker shutdown"
    );
    initiate_worker_shutdown();
    worker_run.await.map_err(|run_error| {
        anyhow::anyhow!("Temporal worker loop failed during shutdown: {run_error}")
    })?;
    if shutdown_reason == WorkerShutdownReason::MaxJobsStarted {
        drain_pending_workflow_finalizations(&core_runtime, client, task_queue).await;
    }
    tracing::info!(?shutdown_reason, "Temporal worker shut down cleanly");
    Ok(())
}

/// A worker allowed at most N jobs never needs more than N concurrent slots;
/// capping makes the max-jobs bound exact (no post-bound poll can start an
/// excess job while the shutdown request propagates).
fn bounded_activity_slots(activity_slots: usize, bounds: WorkerLifecycleBounds) -> usize {
    match bounds.max_jobs {
        Some(max_jobs) => activity_slots.min(usize::try_from(max_jobs.get()).unwrap_or(usize::MAX)),
        None => activity_slots,
    }
}

/// Resolves when the platform asks this process to stop: SIGTERM (Batch task
/// termination, Spot's ~30s preemption warning, `docker stop`) or ctrl-c.
async fn termination_signal_received() {
    #[cfg(unix)]
    {
        let mut sigterm_signals =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .expect("installing the SIGTERM handler");
        tokio::select! {
            _ = sigterm_signals.recv() => {}
            _ = tokio::signal::ctrl_c() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

/// How long the post-shutdown workflow-only pass keeps polling for the
/// finalization workflow task of the jobs this worker just completed.
const WORKFLOW_FINALIZATION_DRAIN_PERIOD: Duration = Duration::from_secs(10);

/// After a max-jobs shutdown, the last activity's completion schedules a
/// workflow task (memo the result, close the workflow) that this worker can
/// no longer poll — `initiate_shutdown` stops ALL polling immediately. At
/// scale-to-zero that task would strand until the next worker appears, so run
/// a brief workflow-only worker to let the job close. Best-effort: failures
/// are logged, never turned into a non-zero exit.
async fn drain_pending_workflow_finalizations(
    core_runtime: &CoreRuntime,
    client: Client,
    task_queue: &'static str,
) {
    let drain_outcome = async {
        let worker_options = WorkerOptions::new(task_queue)
            .task_types(temporalio_common::worker::WorkerTaskTypes::workflow_only())
            .tuner(Arc::new(TunerHolder::fixed_size(4, 1, 1, 1)))
            .register_workflow::<ParetoJobWorkflow>()
            .map_err(|registration_error| {
                anyhow::anyhow!("registering the job workflow: {registration_error}")
            })?
            .register_workflow::<ParetoStagedJobWorkflow>()
            .map_err(|registration_error| {
                anyhow::anyhow!("registering the staged workflow: {registration_error}")
            })?
            .build();
        let mut worker = Worker::new(core_runtime, client, worker_options)
            .map_err(|worker_error| anyhow::anyhow!("building the drain worker: {worker_error}"))?;
        let initiate_drain_shutdown = worker.shutdown_handle();
        let mut drain_run = Box::pin(worker.run());
        tokio::select! {
            run_result = &mut drain_run => {
                return run_result
                    .map_err(|run_error| anyhow::anyhow!("drain worker loop failed: {run_error}"));
            }
            () = tokio::time::sleep(WORKFLOW_FINALIZATION_DRAIN_PERIOD) => {}
        }
        initiate_drain_shutdown();
        drain_run
            .await
            .map_err(|run_error| anyhow::anyhow!("drain worker loop failed: {run_error}"))
    }
    .await;
    if let Err(drain_error) = drain_outcome {
        tracing::warn!(%drain_error, "workflow finalization drain failed; the terminal workflow task will be processed by the next worker on this queue");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_chunks_progress_pins_the_temporal_memo_shape() {
        let progress = serde_json::to_value(StagedJobProgress {
            staged: StagedJobProgressSnapshot {
                stage: StagedStage::ProcessChunks,
                chunks_total: 4,
                chunks_done: 2,
                episodes_done: 6,
                frames_indexed: 48,
            },
        })
        .expect("staged progress serializes");

        assert_eq!(
            progress,
            serde_json::json!({
                "staged": {
                    "stage": "process_chunks",
                    "chunks_total": 4,
                    "chunks_done": 2,
                    "episodes_done": 6,
                    "frames_indexed": 48
                }
            })
        );
    }

    #[test]
    fn progress_reporter_keeps_only_the_latest_snapshot() {
        let progress_state = HeartbeatProgressState::new();
        assert_eq!(progress_state.latest_snapshot(), None);
        progress_state.record_progress(serde_json::json!({ "frames_done": 1 }));
        progress_state.record_progress(serde_json::json!({ "frames_done": 2 }));
        assert_eq!(
            progress_state.latest_snapshot(),
            Some(serde_json::json!({ "frames_done": 2 }))
        );
    }

    /// Guard for the acquisition in-flight bound: only acquisition schedules
    /// chunks in bounded waves — every other kind
    /// hands scheduling to its class task queue.
    #[test]
    fn only_acquisition_bounds_its_chunk_wave() {
        assert_eq!(
            staged_chunk_wave_size(JobKind::Acquisition),
            Some(ACQUISITION_CHUNK_WAVE_SIZE)
        );
        for unbounded_kind in [
            JobKind::Conversion,
            JobKind::Ingest,
            JobKind::Export,
            JobKind::Backfill,
        ] {
            assert_eq!(staged_chunk_wave_size(unbounded_kind), None);
        }
    }

    #[test]
    fn every_worker_class_has_a_stable_distinct_task_queue() {
        let task_queues = [
            task_queue_for_worker_class(WorkerClass::GpuEmbedding),
            task_queue_for_worker_class(WorkerClass::GpuMedia),
            task_queue_for_worker_class(WorkerClass::Cpu),
        ];
        assert_eq!(
            task_queues
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            3
        );
    }

    #[test]
    fn search_enabling_work_outranks_pipeline_staging_which_outranks_maintenance() {
        assert!(
            priority_key_for_job_kind(JobKind::Ingest)
                < priority_key_for_job_kind(JobKind::Acquisition)
        );
        assert!(
            priority_key_for_job_kind(JobKind::Acquisition)
                < priority_key_for_job_kind(JobKind::Backfill)
        );
        assert_eq!(
            priority_key_for_job_kind(JobKind::Ingest),
            priority_key_for_job_kind(JobKind::Export)
        );
    }

    #[test]
    fn visibility_queries_compose_the_filter_dimensions() {
        const ALL_JOB_WORKFLOW_TYPES: &str = "WorkflowType IN ('ParetoJobWorkflow', \
                                              'ParetoJobFanoutWorkflow', \
                                              'ParetoStagedJobWorkflow')";
        assert_eq!(
            TemporalJobControlPlane::visibility_query(&JobListFilter::default()),
            ALL_JOB_WORKFLOW_TYPES
        );
        assert_eq!(
            TemporalJobControlPlane::visibility_query(&JobListFilter {
                dataset_selection: pareto_jobs::JobDatasetSelection::One(
                    pareto_api_types::ScopedDatasetId::parse(
                        pareto_api_types::DataScope::Public,
                        "robot-dataset",
                    )
                    .expect("valid dataset"),
                ),
                kind: Some(JobKind::Ingest),
                status: Some(JobStatus::Failed),
            }),
            format!(
                "{ALL_JOB_WORKFLOW_TYPES} \
                 AND ParetoDatasetId = 'robot-dataset' \
                 AND ParetoJobKind = 'ingest' \
                 AND ExecutionStatus IN ('Failed', 'TimedOut')"
            )
        );
        assert_eq!(
            TemporalJobControlPlane::visibility_query(&JobListFilter {
                status: Some(JobStatus::Queued),
                ..JobListFilter::default()
            }),
            format!("{ALL_JOB_WORKFLOW_TYPES} AND ExecutionStatus = 'Running'")
        );
    }

    #[test]
    fn payload_codecs_round_trip_json_and_keywords() {
        let value = serde_json::json!({"episode_index": 3, "type": "episode_started"});
        assert_eq!(decode_json_payload(&json_payload(&value)), Some(value));

        let keyword = keyword_search_attribute_payload("ingest");
        assert_eq!(
            keyword.metadata.get("type").map(Vec::as_slice),
            Some(b"Keyword".as_slice())
        );
        assert_eq!(
            decode_json_payload(&keyword),
            Some(serde_json::Value::String("ingest".to_owned()))
        );
    }

    #[test]
    fn job_kinds_round_trip_through_their_search_attribute_encoding() {
        // The ParetoJobKind search attribute is durable, so the literal
        // encodings are pinned — not just the round-trip.
        for (kind, search_attribute_value) in [
            (JobKind::Acquisition, "acquisition"),
            (JobKind::Conversion, "conversion"),
            (JobKind::Ingest, "ingest"),
            (JobKind::Export, "export"),
            (JobKind::Backfill, "backfill"),
        ] {
            assert_eq!(<&str>::from(kind), search_attribute_value);
            assert_eq!(JobKind::from_str(search_attribute_value).ok(), Some(kind));
        }
        assert!(JobKind::from_str("unknown").is_err());
    }

    // --- Running-lifecycle projection --------------------------------------

    use temporalio_common::protos::temporal::api::failure::v1::Failure;

    fn started_pending_activity(
        attempt: i32,
        last_failure: Option<Failure>,
    ) -> PendingActivityInfo {
        PendingActivityInfo {
            state: PendingActivityState::Started as i32,
            attempt,
            last_failure,
            ..Default::default()
        }
    }

    #[test]
    fn a_retrying_activity_surfaces_the_deepest_cause_of_the_previous_attempt() {
        let wrapped_failure = Failure {
            message: "Activity task failed".to_owned(),
            cause: Some(Box::new(Failure {
                message: "embed endpoint refused connection".to_owned(),
                ..Default::default()
            })),
            ..Default::default()
        };
        let pending_activity = started_pending_activity(3, Some(wrapped_failure));

        let (lifecycle, updated_at_unix_secs) =
            running_lifecycle_from_pending_activity(Some(&pending_activity), None, 7);

        assert_eq!(
            lifecycle,
            ProjectedJobLifecycle::Running {
                attempts: 3,
                progress: None,
                last_attempt_failure: Some("embed endpoint refused connection".to_owned()),
            }
        );
        assert_eq!(
            updated_at_unix_secs, 7,
            "no heartbeat yet falls back to the creation time"
        );
    }

    #[test]
    fn a_first_attempt_activity_projects_running_without_a_failure() {
        let pending_activity = started_pending_activity(1, None);
        let (lifecycle, _) =
            running_lifecycle_from_pending_activity(Some(&pending_activity), None, 0);
        assert_eq!(
            lifecycle,
            ProjectedJobLifecycle::Running {
                attempts: 1,
                progress: None,
                last_attempt_failure: None,
            }
        );
    }

    #[test]
    fn a_coordinator_without_activities_projects_running_from_memo_progress_alone() {
        let memo_progress = serde_json::json!({"staged": {"stage": "embed"}});
        let (lifecycle, _) =
            running_lifecycle_from_pending_activity(None, Some(memo_progress.clone()), 0);
        assert_eq!(
            lifecycle,
            ProjectedJobLifecycle::Running {
                attempts: 0,
                progress: Some(memo_progress),
                last_attempt_failure: None,
            }
        );
    }

    #[test]
    fn a_scheduled_but_unstarted_activity_projects_queued() {
        let pending_activity = PendingActivityInfo {
            state: PendingActivityState::Scheduled as i32,
            attempt: 1,
            ..Default::default()
        };
        let (lifecycle, _) =
            running_lifecycle_from_pending_activity(Some(&pending_activity), None, 0);
        assert_eq!(lifecycle, ProjectedJobLifecycle::Queued);
    }

    // --- Bounded worker lifecycle ------------------------------------------

    fn lifecycle_bounds(
        max_jobs: Option<u32>,
        idle_timeout: Option<Duration>,
    ) -> WorkerLifecycleBounds {
        WorkerLifecycleBounds {
            max_jobs: max_jobs.map(|count| NonZeroU32::new(count).expect("non-zero max jobs")),
            idle_timeout,
        }
    }

    #[tokio::test(start_paused = true)]
    async fn max_jobs_bound_triggers_on_the_nth_start_and_not_before() {
        let lifecycle = WorkerLifecycle::new(lifecycle_bounds(Some(2), None));

        let _first_running_job = lifecycle.on_job_started();
        let premature =
            tokio::time::timeout(Duration::from_hours(1), lifecycle.bound_reached()).await;
        assert!(
            premature.is_err(),
            "one started job of two must not trigger shutdown"
        );

        let _second_running_job = lifecycle.on_job_started();
        assert_eq!(
            lifecycle.bound_reached().await,
            WorkerShutdownReason::MaxJobsStarted,
            "the second start reaches the bound even while both jobs still run"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn idle_timeout_fires_from_startup_when_no_job_ever_arrives() {
        let lifecycle = WorkerLifecycle::new(lifecycle_bounds(None, Some(Duration::from_mins(5))));
        assert_eq!(
            lifecycle.bound_reached().await,
            WorkerShutdownReason::IdleTimeoutElapsed
        );
    }

    #[tokio::test(start_paused = true)]
    async fn idle_timer_is_suppressed_while_a_job_runs_and_rearms_when_the_last_finishes() {
        let lifecycle = WorkerLifecycle::new(lifecycle_bounds(None, Some(Duration::from_mins(5))));

        let first_running_job = lifecycle.on_job_started();
        let second_running_job = lifecycle.on_job_started();
        let while_running =
            tokio::time::timeout(Duration::from_hours(2), lifecycle.bound_reached()).await;
        assert!(
            while_running.is_err(),
            "the idle timer must not fire while jobs are running"
        );

        drop(first_running_job);
        let still_one_running =
            tokio::time::timeout(Duration::from_hours(2), lifecycle.bound_reached()).await;
        assert!(
            still_one_running.is_err(),
            "one finished job of two leaves the worker busy"
        );

        drop(second_running_job);
        assert_eq!(
            lifecycle.bound_reached().await,
            WorkerShutdownReason::IdleTimeoutElapsed,
            "the timer rearms when the last running job finishes"
        );
    }

    /// The failure path of an activity (guard dropped by an `Err` return,
    /// exactly like a business-terminal staged finalize) must rearm the idle
    /// timer — the #198 leak was this accounting never returning to zero.
    #[tokio::test(start_paused = true)]
    async fn a_guard_dropped_on_an_error_return_path_rearms_the_idle_timer() {
        fn terminally_failing_activity(lifecycle: &Arc<WorkerLifecycle>) -> Result<(), String> {
            let _running_job_guard = lifecycle.on_job_started();
            Err("synthetic terminal failure".to_owned())
        }

        let lifecycle = WorkerLifecycle::new(lifecycle_bounds(None, Some(Duration::from_mins(5))));
        assert!(terminally_failing_activity(&lifecycle).is_err());

        assert_eq!(
            lifecycle.bound_reached().await,
            WorkerShutdownReason::IdleTimeoutElapsed,
            "a failed job's guard drop must free the worker for idle-exit"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn unbounded_lifecycle_never_requests_shutdown() {
        let lifecycle = WorkerLifecycle::new(WorkerLifecycleBounds::default());
        let _running_job_churn = lifecycle.on_job_started();
        let outcome =
            tokio::time::timeout(Duration::from_hours(720), lifecycle.bound_reached()).await;
        assert!(outcome.is_err(), "no bounds means run forever");
    }

    // --- Local attempt-deadline watchdog ------------------------------------

    /// Paused Tokio time freezes `tokio::time::Instant::now()`, so only the
    /// real `SystemTime::now()` drift between the two calls needs tolerance.
    #[tokio::test(start_paused = true)]
    async fn local_attempt_deadline_fires_a_grace_after_the_server_deadline() {
        let grace = Duration::from_mins(1);
        let real_clock_drift_tolerance = Duration::from_secs(5);

        assert_eq!(
            local_attempt_deadline(None, grace),
            None,
            "no server deadline means no watchdog (today's unbounded behavior)"
        );

        let long_past_deadline = SystemTime::now() - Duration::from_hours(1);
        let already_due = local_attempt_deadline(Some(long_past_deadline), grace)
            .expect("a server deadline yields a watchdog");
        assert!(
            already_due <= tokio::time::Instant::now(),
            "a deadline further past than the grace is already due"
        );

        let ten_minutes_out = SystemTime::now() + Duration::from_mins(10);
        let watchdog_deadline = local_attempt_deadline(Some(ten_minutes_out), grace)
            .expect("a server deadline yields a watchdog");
        let expected = tokio::time::Instant::now() + Duration::from_mins(10) + grace;
        assert!(
            watchdog_deadline <= expected
                && watchdog_deadline >= expected - real_clock_drift_tolerance,
            "the watchdog fires the grace after the remaining server time"
        );
    }

    // --- Minimum-build fence -------------------------------------------------

    #[test]
    fn build_epoch_parsing_treats_unset_blank_and_garbage_as_unfenced() {
        assert_eq!(parse_build_epoch(Some("1752787200")), 1_752_787_200);
        assert_eq!(
            parse_build_epoch(Some("  1752787200\n")),
            1_752_787_200,
            "surrounding whitespace is trimmed"
        );
        assert_eq!(parse_build_epoch(None), 0, "unset = unfenced dev build");
        assert_eq!(parse_build_epoch(Some("")), 0);
        assert_eq!(parse_build_epoch(Some("   ")), 0);
        assert_eq!(parse_build_epoch(Some("not-a-timestamp")), 0);
        assert_eq!(parse_build_epoch(Some("-1752787200")), 0);
    }

    #[test]
    fn stale_worker_build_refusal_decision_table() {
        // An unfenced job (minimum 0) is accepted by EVERY worker, including
        // an unstamped (epoch-0) dev build.
        assert_eq!(stale_worker_build_refusal(0, 0), None);
        assert_eq!(stale_worker_build_refusal(0, 1_752_787_200), None);
        // Equal and newer builds are accepted.
        assert_eq!(
            stale_worker_build_refusal(1_752_787_200, 1_752_787_200),
            None
        );
        assert_eq!(
            stale_worker_build_refusal(1_752_787_200, 1_752_787_201),
            None
        );
        // A worker older than the minimum refuses, naming both epochs.
        let refusal_message = stale_worker_build_refusal(1_752_787_200, 1_600_000_000)
            .expect("an older build must refuse");
        assert!(refusal_message.contains("1600000000"));
        assert!(refusal_message.contains("1752787200"));
        assert!(refusal_message.contains("rotated worker"));
        // An UNSTAMPED worker refuses a fenced job: it cannot prove freshness.
        assert!(stale_worker_build_refusal(1_752_787_200, 0).is_some());
    }

    #[test]
    fn for_submission_stamps_the_submitters_build_epoch_as_the_fence_minimum() {
        let request = JobWorkflowRequest::for_submission(
            JobSubmission {
                dataset: pareto_api_types::ScopedDatasetId::parse(
                    pareto_api_types::DataScope::Public,
                    "robot-dataset",
                )
                .expect("valid dataset"),
                kind: JobKind::Ingest,
                spec: serde_json::json!({"path": "gs://raw"}),
                actor: "fence-test".to_owned(),
            },
            1_752_787_200,
        );
        assert_eq!(request.minimum_worker_build_epoch, 1_752_787_200);
    }

    #[test]
    fn activity_slots_are_capped_at_max_jobs() {
        assert_eq!(
            bounded_activity_slots(8, lifecycle_bounds(Some(1), None)),
            1
        );
        assert_eq!(
            bounded_activity_slots(2, lifecycle_bounds(Some(5), None)),
            2
        );
        assert_eq!(bounded_activity_slots(8, lifecycle_bounds(None, None)), 8);
    }
}
