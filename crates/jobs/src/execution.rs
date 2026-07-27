//! The transport-agnostic executor contract.
//!
//! The production Temporal worker and the in-memory test control plane both
//! drive the SAME executor through these types, so server tests exercise the
//! real execution path without an orchestration backend. One delivery hands
//! the executor everything it needs ([`JobExecutionRequest`]) plus a progress
//! sink; the executor's return value IS the job's terminal outcome — there is
//! no separate record to claim or finish.

use std::num::NonZeroU32;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use pareto_api_types::ScopedDatasetId;

use crate::domain::{JobId, JobKind};

/// Everything one delivery hands the executor. The spec rides the delivery
/// itself (specs are small JSON); redelivered attempts of the same run carry
/// identical requests apart from [`Self::attempt_number`] and
/// [`Self::prior_progress`].
#[derive(Debug, Clone)]
pub struct JobExecutionRequest {
    /// Tenant-qualified dataset this execution operates on.
    pub dataset: ScopedDatasetId,
    /// The job (= workflow) id.
    pub job_id: JobId,
    /// The current run of this id. Singleton ids are reused across
    /// resubmissions; the run id distinguishes them (and stays stable across
    /// attempt retries within one run, which is what makes ingest crash-resume
    /// reopen the same build directory).
    pub run_id: String,
    /// What the job does.
    pub kind: JobKind,
    /// Opaque parameters (server-defined shape).
    pub spec: serde_json::Value,
    /// Who requested the job.
    pub actor: String,
    /// Execution attempt within this run (>= 1).
    pub attempt_number: NonZeroU32,
    /// The last progress snapshot recorded by the previous attempt of this
    /// run, if any (heartbeat details survive attempt boundaries).
    pub prior_progress: Option<serde_json::Value>,
}

/// A control-plane cancellation fence shared with side-effectful executors.
/// Cancellation and the one guarded final operation race through an atomic
/// state transition, so neither participant waits for blocking work owned by
/// the other.
#[derive(Debug, Clone)]
pub struct JobCancellationSignal {
    state: Arc<AtomicU8>,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JobCancellationState {
    Available = 0,
    CancellationWon = 1,
    GuardedOperationWon = 2,
}

/// Which side won the cancellation fence when cancellation was requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobCancellationRequestOutcome {
    /// Cancellation claimed the fence before the guarded operation began.
    CancellationWon,
    /// Cancellation had already claimed the fence.
    CancellationAlreadyRequested,
    /// The guarded operation claimed the fence first and may still be running.
    GuardedOperationWon,
}

impl Default for JobCancellationSignal {
    fn default() -> Self {
        Self {
            state: Arc::new(AtomicU8::new(JobCancellationState::Available as u8)),
        }
    }
}

impl JobCancellationSignal {
    /// Atomically prevents the guarded operation from starting when
    /// cancellation wins, without waiting when the operation won first.
    pub fn request_cancellation(&self) -> JobCancellationRequestOutcome {
        match self.state.compare_exchange(
            JobCancellationState::Available as u8,
            JobCancellationState::CancellationWon as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => JobCancellationRequestOutcome::CancellationWon,
            Err(current_state) if current_state == JobCancellationState::CancellationWon as u8 => {
                JobCancellationRequestOutcome::CancellationAlreadyRequested
            }
            Err(current_state)
                if current_state == JobCancellationState::GuardedOperationWon as u8 =>
            {
                JobCancellationRequestOutcome::GuardedOperationWon
            }
            Err(unexpected_state) => {
                unreachable!("job cancellation signal entered invalid state {unexpected_state}")
            }
        }
    }

    /// Runs the one guarded final `operation` when it wins the atomic fence, or
    /// returns `None` when cancellation or an earlier operation won first.
    pub fn run_if_not_cancelled<Output>(
        &self,
        operation: impl FnOnce() -> Output,
    ) -> Option<Output> {
        self.state
            .compare_exchange(
                JobCancellationState::Available as u8,
                JobCancellationState::GuardedOperationWon as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .ok()
            .map(|_| operation())
    }
}

#[cfg(test)]
mod cancellation_signal_tests {
    use std::sync::{Barrier, mpsc};
    use std::time::Duration;

    use super::*;

    #[test]
    fn cancellation_prevents_the_guarded_operation_and_is_idempotent() {
        let cancellation_signal = JobCancellationSignal::default();
        let operation_ran = AtomicU8::new(0);

        assert_eq!(
            cancellation_signal.request_cancellation(),
            JobCancellationRequestOutcome::CancellationWon
        );
        assert_eq!(
            cancellation_signal.run_if_not_cancelled(|| {
                operation_ran.store(1, Ordering::Release);
            }),
            None
        );
        assert_eq!(operation_ran.load(Ordering::Acquire), 0);
        assert_eq!(
            cancellation_signal.request_cancellation(),
            JobCancellationRequestOutcome::CancellationAlreadyRequested
        );
    }

    #[test]
    fn the_guarded_operation_prevents_later_cancellation_from_claiming_the_fence() {
        let cancellation_signal = JobCancellationSignal::default();

        assert_eq!(
            cancellation_signal.run_if_not_cancelled(|| "published"),
            Some("published")
        );
        assert_eq!(
            cancellation_signal.run_if_not_cancelled(|| "published twice"),
            None
        );
        assert_eq!(
            cancellation_signal.request_cancellation(),
            JobCancellationRequestOutcome::GuardedOperationWon
        );
    }

    #[test]
    fn cancellation_does_not_wait_for_the_winning_operation_to_finish() {
        let cancellation_signal = JobCancellationSignal::default();
        let operation_signal = cancellation_signal.clone();
        let (operation_started_sender, operation_started_receiver) = mpsc::channel();
        let (release_operation_sender, release_operation_receiver) = mpsc::channel();
        let operation_thread = std::thread::spawn(move || {
            operation_signal.run_if_not_cancelled(|| {
                operation_started_sender
                    .send(())
                    .expect("report operation start");
                release_operation_receiver
                    .recv()
                    .expect("receive operation release");
            })
        });
        operation_started_receiver
            .recv()
            .expect("operation claimed the fence");

        let (cancellation_outcome_sender, cancellation_outcome_receiver) = mpsc::channel();
        let cancellation_thread = std::thread::spawn(move || {
            cancellation_outcome_sender
                .send(cancellation_signal.request_cancellation())
                .expect("report cancellation outcome");
        });
        let cancellation_outcome =
            cancellation_outcome_receiver.recv_timeout(Duration::from_secs(5));
        release_operation_sender
            .send(())
            .expect("release guarded operation");
        operation_thread.join().expect("operation thread");
        cancellation_thread.join().expect("cancellation thread");

        assert_eq!(
            cancellation_outcome.expect("cancellation must not wait for the guarded operation"),
            JobCancellationRequestOutcome::GuardedOperationWon
        );
    }

    #[test]
    fn concurrent_cancellation_and_operation_have_exactly_one_winner() {
        let cancellation_signal = JobCancellationSignal::default();
        let starting_barrier = Arc::new(Barrier::new(3));

        let operation_signal = cancellation_signal.clone();
        let operation_barrier = Arc::clone(&starting_barrier);
        let operation_thread = std::thread::spawn(move || {
            operation_barrier.wait();
            operation_signal.run_if_not_cancelled(|| "operation won")
        });

        let cancellation_thread_signal = cancellation_signal;
        let cancellation_barrier = Arc::clone(&starting_barrier);
        let cancellation_thread = std::thread::spawn(move || {
            cancellation_barrier.wait();
            cancellation_thread_signal.request_cancellation()
        });

        starting_barrier.wait();
        let operation_outcome = operation_thread.join().expect("operation thread");
        let cancellation_outcome = cancellation_thread.join().expect("cancellation thread");

        match cancellation_outcome {
            JobCancellationRequestOutcome::CancellationWon => {
                assert_eq!(operation_outcome, None);
            }
            JobCancellationRequestOutcome::GuardedOperationWon => {
                assert_eq!(operation_outcome, Some("operation won"));
            }
            JobCancellationRequestOutcome::CancellationAlreadyRequested => {
                panic!("only one cancellation request was issued")
            }
        }
    }
}

/// Sink for progress snapshots. Production records them as activity heartbeat
/// details (readable through the control plane's job views); the in-memory
/// fake stores them on the fake job.
pub trait JobProgressReporter: Send + Sync {
    /// Records the latest progress snapshot (server-defined shape). Best
    /// effort: reporting must never fail the job.
    fn record_progress(&self, snapshot: serde_json::Value);

    /// Returns the control plane's cancellation fence when this delivery can
    /// be cancelled independently of dropping its executor future.
    fn cancellation_signal(&self) -> Option<JobCancellationSignal> {
        None
    }
}

/// Why an execution did not produce a business result.
#[derive(Debug, Clone)]
pub struct JobExecutionFailure {
    /// Human-readable failure reason, recorded as the job's error.
    pub message: String,
    /// Whether redelivery could change the outcome.
    pub retry: FailureRetry,
}

impl JobExecutionFailure {
    /// A deterministic business outcome: the job fails now with `message`.
    #[must_use]
    pub fn business_terminal(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            retry: FailureRetry::BusinessTerminal,
        }
    }

    /// Infrastructure trouble: the control plane redelivers with backoff.
    #[must_use]
    pub fn transient(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            retry: FailureRetry::Transient,
        }
    }
}

/// Whether a failed execution should be redelivered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureRetry {
    /// A deterministic business outcome; the job fails immediately and is
    /// never redelivered.
    BusinessTerminal,
    /// Infrastructure trouble; the control plane retries with backoff up to
    /// its delivery budget.
    Transient,
}

/// A boxed future returned by a [`JobExecutor`].
pub type JobExecutionFuture =
    Pin<Box<dyn Future<Output = Result<serde_json::Value, JobExecutionFailure>> + Send + 'static>>;

/// The executor callback the control plane invokes per delivery. `Ok` carries
/// the terminal result recorded as the job's final progress (export report,
/// backfill completion, ingest summary — server-defined shapes).
pub type JobExecutor = Arc<
    dyn Fn(JobExecutionRequest, Arc<dyn JobProgressReporter>) -> JobExecutionFuture + Send + Sync,
>;

/// One contiguous chunk of a staged build's frozen episode selection — the
/// staged workflow's unit of work, retry, and durability. Wire mirror of the
/// ingest library's `EpisodeChunk`; the server converts at the boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StagedChunkRange {
    /// Position in the plan's chunk list; names the chunk's durable marker.
    pub chunk_index: u32,
    /// First episode position (into the plan's selected-episode list).
    pub start_position: u64,
    /// One past the last episode position.
    pub end_position_exclusive: u64,
}

/// The plan step's result: everything the staged workflow needs to drive the
/// remaining steps. Small by construction — the full plan (with the entire
/// episode selection) lives in the build directory, never in histories.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StagedPlanSummary {
    /// Index-root-relative content-addressed build directory.
    pub build_dir: String,
    /// The frozen chunk ranges, one chunk step each.
    pub chunks: Vec<StagedChunkRange>,
    /// Episodes in the frozen selection.
    pub total_episodes: u32,
    /// A complete manifest is already sealed in the build directory: the
    /// workflow skips straight to publish.
    pub already_complete: bool,
}

/// One chunk step's result, aggregated by the workflow into memo progress.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct StagedChunkSummary {
    /// Which chunk completed (or was found already complete).
    pub chunk_index: u32,
    /// Episodes durably indexed by the winning attempt.
    pub episodes: u32,
    /// Frame rows durably committed by the winning attempt.
    pub frames_indexed: u64,
    /// Episodes quarantined by the winning attempt (central budget gate
    /// runs at finalize).
    pub episodes_quarantined: u32,
}

/// One named step of a staged job. Every payload is explicit data — a step
/// executor never reads state it could be handed. Serialized because steps
/// ride activity payloads.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(tag = "step", rename_all = "snake_case")]
pub enum StagedStep {
    /// Freeze the build plan into its content-addressed directory; returns a
    /// [`StagedPlanSummary`].
    PlanBuild,
    /// Build ONE chunk of the plan into attempt-scoped artifacts (embed an
    /// episode range for ingest, convert one for conversion); returns a
    /// [`StagedChunkSummary`]. Idempotent via the chunk's durable markers.
    BuildChunk {
        build_dir: String,
        chunk: StagedChunkRange,
        /// Unique id of this delivery attempt (derived from run id and
        /// activity attempt by the transport), naming the attempt-scoped
        /// prefix losing/zombie attempts strand garbage under.
        attempt_id: String,
    },
    /// Verify every chunk's markers, merge/derive the global artifacts, and
    /// seal the completion manifest LAST.
    FinalizeBuild { build_dir: String },
    /// CAS-publish the sealed build as active and start follow-up backfills.
    /// Ingest only — kinds whose seal IS the terminal artifact skip it.
    PublishBuild { build_dir: String },
}

/// Everything one staged-step delivery hands the executor.
#[derive(Debug, Clone)]
pub struct StagedStepRequest {
    /// Tenant-qualified dataset this staged execution operates on.
    pub dataset: ScopedDatasetId,
    /// The job (= workflow) id.
    pub job_id: JobId,
    /// The current run of this id.
    pub run_id: String,
    /// What the job does.
    pub kind: JobKind,
    /// Opaque parameters (server-defined shape).
    pub spec: serde_json::Value,
    /// Who requested the job.
    pub actor: String,
    /// Delivery attempt of THIS step within this run (>= 1).
    pub attempt_number: NonZeroU32,
    /// The step to run.
    pub step: StagedStep,
}

/// The staged-step callback the control plane invokes once per step
/// delivery: one named step in, that step's result out (JSON, parsed by the
/// workflow where it needs structure). The same [`JobExecutionFailure`]
/// taxonomy governs redelivery.
pub type StagedStepExecutor = Arc<
    dyn Fn(StagedStepRequest, Arc<dyn JobProgressReporter>) -> JobExecutionFuture + Send + Sync,
>;
