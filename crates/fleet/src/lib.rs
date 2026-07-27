//! Elastic worker fleet: manual Google Batch Spot capacity for the two
//! preemptible worker classes (`gpu-media`, `cpu`).
//!
//! Temporal remains the durable job control plane; Google Batch only provides
//! temporary machines. `pareto fleet scale` submits one Batch job whose tasks
//! each run a BOUNDED worker (`pareto worker --idle-timeout … [--max-jobs …]`),
//! so scale-in happens by natural exit — the fleet never preempts a worker
//! that is executing a job, and a scaler mistake costs startup time, not
//! correctness (Temporal redelivers on lease expiry).
//!
//! This crate deliberately has no Temporal dependency: it renders and submits
//! Batch job payloads ([`batch_payload`]) over a minimal REST client
//! ([`GoogleBatchClient`]). Queue backlog observation lives in
//! `pareto-temporal` (`describe_task_queue_backlog`); the CLI composes the
//! two.

use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::str::FromStr;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use nutype::nutype;

mod batch_client;
mod batch_payload;

pub use batch_client::{GcpAccessTokenSource, GoogleBatchClient, gcp_access_token_source_from_env};
pub use batch_payload::{
    DEFAULT_CPU_MACHINE_TYPE, DEFAULT_GPU_MEDIA_G4_MACHINE_TYPE, DEFAULT_GPU_MEDIA_MACHINE_TYPE,
    batch_job_for_scale_request,
};

/// The two elastic classes. The warm `gpu-embedding` class is deliberately
/// not scalable here: every Spot replacement would pay the embedding-model
/// warmup again.
///
/// The kebab-case strum strings are the durable Batch job label values, so
/// `serialize_all` must not change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::EnumString, strum::IntoStaticStr)]
#[strum(serialize_all = "kebab-case")]
pub enum ElasticWorkerClass {
    /// Dataset conversion + preview transcode backfills (1×L4 Spot).
    GpuMedia,
    /// Acquisition, export, and non-transcode backfills (CPU Spot).
    Cpu,
}

impl ElasticWorkerClass {
    /// The `pareto worker --class …` argument and the Batch job label value.
    #[must_use]
    pub fn as_worker_class_argument(self) -> &'static str {
        self.into()
    }

    /// Parses the label value written by [`Self::as_worker_class_argument`].
    #[must_use]
    pub fn from_label_value(label_value: &str) -> Option<Self> {
        Self::from_str(label_value).ok()
    }
}

/// A validated Google Batch job id: a lowercase letter followed by up to 62
/// lowercase letters, digits, or hyphens, not ending with a hyphen.
#[nutype(
    validate(predicate = |name| is_valid_batch_job_name(name)),
    derive(Debug, Clone, PartialEq, Eq, AsRef)
)]
pub struct BatchJobName(String);

fn is_valid_batch_job_name(name: &str) -> bool {
    let starts_with_lowercase_letter = name
        .chars()
        .next()
        .is_some_and(|first_character| first_character.is_ascii_lowercase());
    let has_valid_characters = name.chars().all(|character| {
        character.is_ascii_lowercase() || character.is_ascii_digit() || character == '-'
    });
    name.len() <= 63 && starts_with_lowercase_letter && has_valid_characters && !name.ends_with('-')
}

impl BatchJobName {
    /// # Errors
    ///
    /// Fails when the name violates the Batch job-id character rules.
    pub fn parse(name: &str) -> anyhow::Result<Self> {
        Self::try_new(name.to_owned()).map_err(|_| {
            anyhow::anyhow!("Batch job id {name:?} must match ^[a-z]([a-z0-9-]{{0,61}}[a-z0-9])?$")
        })
    }

    /// A collision-resistant generated id: `pareto-<class>-<epoch-seconds>`.
    #[must_use]
    pub fn generated_for_class(worker_class: ElasticWorkerClass, submitted_at: SystemTime) -> Self {
        let epoch_seconds = submitted_at
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        Self::try_new(format!(
            "pareto-{}-{epoch_seconds}",
            worker_class.as_worker_class_argument()
        ))
        .expect("generated Batch job names satisfy the provider contract")
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        self.as_ref()
    }
}

/// How Batch provisions the worker VMs. Spot is the default (the fleet is
/// preemption-safe by design); the other two are the operator's escape
/// hatches when the region's Spot pool is exhausted — Standard when the work
/// can't wait, flex-start when it can queue for an uninterrupted hold.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "SCREAMING_SNAKE_CASE")]
pub enum ProvisioningModel {
    #[default]
    Spot,
    Standard,
    /// DWS flex-start: the job queues until Dynamic Workload Scheduler grants
    /// capacity (drawing on the same PREEMPTIBLE quota as Spot), then runs
    /// uninterrupted for up to 7 days — no Spot-reclaim churn.
    FlexStart,
}

impl ProvisioningModel {
    #[must_use]
    pub fn as_api_value(self) -> &'static str {
        self.into()
    }

    /// The `reservation` value Batch requires on the same `InstancePolicy`,
    /// if any: a DWS flex-start hold cannot draw from reservations, so
    /// `FLEX_START` must carry an explicit `NO_RESERVATION`; the other
    /// models leave the field unset.
    #[must_use]
    pub fn required_reservation_api_value(self) -> Option<&'static str> {
        match self {
            Self::Spot | Self::Standard => None,
            Self::FlexStart => Some("NO_RESERVATION"),
        }
    }
}

/// GPU family for the `gpu-media` class. `L4` (the G2 machine family) uses
/// Batch's driver auto-install on the default image. `G4` (RTX PRO 6000
/// Blackwell) needs a pre-baked base image carrying the GRID driver plus
/// hyperdisk boot/scratch disks — Batch's `installGpuDrivers` does not support
/// Blackwell and G4 rejects `pd-*` disks — so a `boot_image` is required.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GpuFamily {
    #[default]
    L4,
    G4,
}

/// How long a fleet worker sticks around. The two modes are mutually
/// exclusive scale-in strategies, so they are one enum rather than a bag of
/// optional knobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FleetWorkerRetention {
    /// Elastic burst capacity: exit 0 once the queue stays dry for the
    /// timeout; the Batch task succeeds and the VM terminates.
    IdleExit { idle_timeout: Duration },
    /// Standing warm capacity: poll indefinitely so jobs start without the
    /// ~10min VM provisioning latency. The Batch task retries generously on
    /// VM-level failures (Spot reclaim, crashes), self-healing across
    /// preemptions; the job recycles when it hits the long run-duration cap
    /// and must be re-warmed (visible as no live job in `fleet status`).
    Warm,
}

/// One manual scale-out: submit a Batch job with `task_count` bounded-worker
/// tasks. Rendering constants (machine shapes, disks, runnables) live in
/// [`batch_payload`]; everything here is what varies per invocation.
#[derive(Debug, Clone)]
pub struct FleetScaleRequest {
    pub worker_class: ElasticWorkerClass,
    pub task_count: NonZeroU32,
    pub job_name: BatchJobName,
    /// Spot by default; Standard or DWS flex-start when the Spot pool is dry.
    pub provisioning_model: ProvisioningModel,
    /// Region hosting the Spot VMs (also the request's location path).
    pub region: String,
    /// Pipeline worker image (runs `pareto worker`).
    pub worker_image: String,
    /// GPU decode sidecar image; required for [`ElasticWorkerClass::GpuMedia`]
    /// (validated at the CLI boundary), ignored for `cpu`.
    pub gpu_decode_image: Option<String>,
    /// GPU family for the `gpu-media` class (ignored for `cpu`). Selects the
    /// machine family, accelerator type, disk type, and driver strategy.
    pub gpu_family: GpuFamily,
    /// Pre-baked boot image for [`GpuFamily::G4`] (Batch can't install the
    /// Blackwell GRID driver). Required when `gpu_family` is `G4`; ignored for
    /// `L4`, which uses Batch's driver auto-install on the default image.
    pub boot_image: Option<String>,
    /// Overrides the class's default machine type.
    pub machine_type_override: Option<String>,
    /// Service account the Batch tasks run as (`pareto-batch-worker@…`).
    pub service_account_email: String,
    /// Data root passed to the worker as `--data-dir`.
    pub data_root: String,
    /// Worker `--max-jobs` passthrough; `None` = unlimited.
    pub max_jobs: Option<NonZeroU32>,
    /// Scale-in strategy: idle-exit burst capacity or a standing warm worker.
    pub retention: FleetWorkerRetention,
    /// Plain environment for the worker container (e.g. `TEMPORAL_ADDRESS`).
    pub plain_environment: Vec<(String, String)>,
    /// Secret environment for the worker container: variable name → Secret
    /// Manager version resource (`projects/…/secrets/…/versions/latest`).
    pub secret_environment: Vec<(String, String)>,
}

/// Lifecycle state of a Batch job, parsed forward-compatibly: `Display`
/// prints the `SCREAMING_SNAKE_CASE` API value, and `Unknown` both absorbs
/// any future state on parse (`#[strum(default)]`) and displays it verbatim.
#[derive(Debug, Clone, PartialEq, Eq, strum::Display, strum::EnumString)]
#[strum(serialize_all = "SCREAMING_SNAKE_CASE")]
pub enum BatchJobState {
    Queued,
    Scheduled,
    Running,
    Succeeded,
    Failed,
    CancellationInProgress,
    Cancelled,
    DeletionInProgress,
    /// A state this binary does not know yet; carries the raw value.
    #[strum(default)]
    Unknown(String),
}

impl BatchJobState {
    #[must_use]
    pub fn from_api_value(state: &str) -> Self {
        Self::from_str(state).expect("the default variant makes parsing infallible")
    }

    /// Whether the job can still add worker capacity.
    #[must_use]
    pub fn is_live(&self) -> bool {
        matches!(self, Self::Queued | Self::Scheduled | Self::Running)
    }
}

/// Observed state of one fleet Batch job (for `pareto fleet status`).
#[derive(Debug, Clone)]
pub struct BatchWorkerJobStatus {
    /// Short job id (the last path segment of the resource name).
    pub job_id: String,
    /// Worker class from the `pareto-worker-class` label, when recognized.
    pub worker_class: Option<ElasticWorkerClass>,
    pub state: BatchJobState,
    /// Task counts by state (`RUNNING`, `SUCCEEDED`, …) from group0.
    pub task_counts_by_state: BTreeMap<String, i64>,
    /// RFC 3339 creation time as reported by the API.
    pub create_time: String,
}

/// What a `fleet rotate` bounded wait should do after one observation of the
/// freshly submitted job's state (`None` = the listing does not show the job
/// yet, which happens briefly right after submission).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RotationWaitStep {
    /// The new fleet reached RUNNING: fresh-image workers are (about to be)
    /// polling the class queue.
    NewFleetIsRunning,
    /// Still provisioning (QUEUED/SCHEDULED, an unknown future state, or not
    /// listed yet); poll again until the caller's deadline.
    KeepWaiting,
    /// The job left the live states without being observed RUNNING; the
    /// rotation failed. Carries the observed state for the operator-facing
    /// error (SUCCEEDED here means the fleet already idle-exited).
    NewFleetTerminated { observed_state: String },
}

/// Pure decision step of the `fleet rotate` wait loop.
#[must_use]
pub fn rotation_wait_step(observed_new_fleet_state: Option<&BatchJobState>) -> RotationWaitStep {
    match observed_new_fleet_state {
        Some(BatchJobState::Running) => RotationWaitStep::NewFleetIsRunning,
        None
        | Some(BatchJobState::Queued | BatchJobState::Scheduled | BatchJobState::Unknown(_)) => {
            RotationWaitStep::KeepWaiting
        }
        Some(
            terminated_state @ (BatchJobState::Succeeded
            | BatchJobState::Failed
            | BatchJobState::CancellationInProgress
            | BatchJobState::Cancelled
            | BatchJobState::DeletionInProgress),
        ) => RotationWaitStep::NewFleetTerminated {
            observed_state: terminated_state.to_string(),
        },
    }
}

/// Live fleet jobs of `worker_class` other than the rotation's new job:
/// older fleets whose workers — possibly on a stale image — may still poll
/// the class queue. `fleet rotate` only REPORTS these (they idle-exit on
/// their own); terminating prod capacity stays an operator-named action.
#[must_use]
pub fn stale_fleet_jobs_for_rotation<'jobs>(
    observed_fleet_jobs: &'jobs [BatchWorkerJobStatus],
    worker_class: ElasticWorkerClass,
    new_job_id: &str,
) -> Vec<&'jobs BatchWorkerJobStatus> {
    observed_fleet_jobs
        .iter()
        .filter(|fleet_job| {
            fleet_job.worker_class == Some(worker_class)
                && fleet_job.state.is_live()
                && fleet_job.job_id != new_job_id
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_job_names_enforce_the_api_character_rules() {
        assert!(BatchJobName::parse("pareto-gpu-media-1784151234").is_ok());
        assert!(BatchJobName::parse("a").is_ok());
        assert!(
            BatchJobName::parse("Pareto-fleet").is_err(),
            "uppercase is rejected"
        );
        assert!(
            BatchJobName::parse("1pareto").is_err(),
            "must start with a letter"
        );
        assert!(
            BatchJobName::parse("pareto-").is_err(),
            "must not end with a hyphen"
        );
        assert!(
            BatchJobName::parse(&format!("a{}", "b".repeat(63))).is_err(),
            "must fit in 63 characters"
        );
    }

    #[test]
    fn generated_job_names_embed_class_and_timestamp() {
        let name = BatchJobName::generated_for_class(
            ElasticWorkerClass::GpuMedia,
            UNIX_EPOCH + Duration::from_secs(1_784_151_234),
        );
        assert_eq!(name.as_str(), "pareto-gpu-media-1784151234");
        BatchJobName::parse(name.as_str()).expect("generated names are valid");
    }

    #[test]
    fn job_states_parse_forward_compatibly() {
        assert_eq!(
            BatchJobState::from_api_value("RUNNING"),
            BatchJobState::Running
        );
        assert!(BatchJobState::from_api_value("SCHEDULED").is_live());
        assert!(!BatchJobState::from_api_value("SUCCEEDED").is_live());
        assert_eq!(
            BatchJobState::from_api_value("SOME_FUTURE_STATE"),
            BatchJobState::Unknown("SOME_FUTURE_STATE".to_owned())
        );
    }

    #[test]
    fn job_states_display_their_api_values_including_unknown_passthrough() {
        for known_state_value in [
            "QUEUED",
            "SCHEDULED",
            "RUNNING",
            "SUCCEEDED",
            "FAILED",
            "CANCELLATION_IN_PROGRESS",
            "CANCELLED",
            "DELETION_IN_PROGRESS",
        ] {
            let parsed_state = BatchJobState::from_api_value(known_state_value);
            assert!(
                !matches!(parsed_state, BatchJobState::Unknown(_)),
                "{known_state_value} must parse to its dedicated variant"
            );
            assert_eq!(parsed_state.to_string(), known_state_value);
        }
        assert_eq!(
            BatchJobState::from_api_value("SOME_FUTURE_STATE").to_string(),
            "SOME_FUTURE_STATE",
            "an unknown state must display its raw API value"
        );
    }

    #[test]
    fn worker_class_and_provisioning_strings_pin_their_durable_api_values() {
        // Batch job labels ride the kebab-case class values; the Batch API
        // requires these exact provisioning-model values.
        for (worker_class, label_value) in [
            (ElasticWorkerClass::GpuMedia, "gpu-media"),
            (ElasticWorkerClass::Cpu, "cpu"),
        ] {
            assert_eq!(worker_class.as_worker_class_argument(), label_value);
            assert_eq!(
                ElasticWorkerClass::from_label_value(label_value),
                Some(worker_class)
            );
        }
        assert_eq!(ElasticWorkerClass::from_label_value("tpu"), None);
        assert_eq!(ProvisioningModel::Spot.as_api_value(), "SPOT");
        assert_eq!(ProvisioningModel::Standard.as_api_value(), "STANDARD");
        assert_eq!(ProvisioningModel::FlexStart.as_api_value(), "FLEX_START");
    }

    #[test]
    fn rotation_wait_steps_classify_every_observation() {
        assert_eq!(
            rotation_wait_step(None),
            RotationWaitStep::KeepWaiting,
            "a just-submitted job may not be listed yet"
        );
        for provisioning_state in [
            BatchJobState::Queued,
            BatchJobState::Scheduled,
            BatchJobState::Unknown("SOME_FUTURE_STATE".to_owned()),
        ] {
            assert_eq!(
                rotation_wait_step(Some(&provisioning_state)),
                RotationWaitStep::KeepWaiting,
                "{provisioning_state:?} keeps the bounded wait polling"
            );
        }
        assert_eq!(
            rotation_wait_step(Some(&BatchJobState::Running)),
            RotationWaitStep::NewFleetIsRunning
        );
        for terminated_state in [
            BatchJobState::Succeeded,
            BatchJobState::Failed,
            BatchJobState::Cancelled,
        ] {
            assert_eq!(
                rotation_wait_step(Some(&terminated_state)),
                RotationWaitStep::NewFleetTerminated {
                    observed_state: terminated_state.to_string()
                },
                "{terminated_state:?} ends the rotation with the observed state"
            );
        }
    }

    fn observed_fleet_job(
        job_id: &str,
        worker_class: Option<ElasticWorkerClass>,
        state: BatchJobState,
    ) -> BatchWorkerJobStatus {
        BatchWorkerJobStatus {
            job_id: job_id.to_owned(),
            worker_class,
            state,
            task_counts_by_state: BTreeMap::new(),
            create_time: "2026-07-20T00:00:00Z".to_owned(),
        }
    }

    #[test]
    fn stale_fleet_jobs_are_live_same_class_and_not_the_new_job() {
        let observed_jobs = vec![
            // The rotation's own job is never stale.
            observed_fleet_job(
                "pareto-gpu-media-new",
                Some(ElasticWorkerClass::GpuMedia),
                BatchJobState::Running,
            ),
            observed_fleet_job(
                "pareto-gpu-media-old-running",
                Some(ElasticWorkerClass::GpuMedia),
                BatchJobState::Running,
            ),
            // QUEUED still counts: it can start polling with the old image.
            observed_fleet_job(
                "pareto-gpu-media-old-queued",
                Some(ElasticWorkerClass::GpuMedia),
                BatchJobState::Queued,
            ),
            // Already idle-exited: no pollers left.
            observed_fleet_job(
                "pareto-gpu-media-old-succeeded",
                Some(ElasticWorkerClass::GpuMedia),
                BatchJobState::Succeeded,
            ),
            // Another class's fleet polls another queue.
            observed_fleet_job(
                "pareto-cpu-old-running",
                Some(ElasticWorkerClass::Cpu),
                BatchJobState::Running,
            ),
            // A job with an unrecognized class label is not this class's.
            observed_fleet_job("pareto-unlabelled", None, BatchJobState::Running),
        ];
        let stale_job_ids: Vec<&str> = stale_fleet_jobs_for_rotation(
            &observed_jobs,
            ElasticWorkerClass::GpuMedia,
            "pareto-gpu-media-new",
        )
        .into_iter()
        .map(|fleet_job| fleet_job.job_id.as_str())
        .collect();
        assert_eq!(
            stale_job_ids,
            [
                "pareto-gpu-media-old-running",
                "pareto-gpu-media-old-queued"
            ]
        );
    }
}
