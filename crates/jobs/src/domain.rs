//! Domain types shared by the [`crate::Catalog`] and [`crate::JobControlPlane`]
//! ports.

use std::collections::BTreeSet;

use nutype::nutype;
use serde::{Deserialize, Serialize};
use pareto_api_types::{DataScope, DatasetId, ScopedDatasetId};

/// Maximum length of one normalized dataset tag.
pub const MAX_DATASET_TAG_LENGTH: usize = 64;

/// A normalized dataset tag suitable for filtering and display. Tags begin
/// with an ASCII lowercase letter or digit and may additionally contain
/// `-`, `_`, and `.`.
#[nutype(
    sanitize(trim, lowercase),
    validate(predicate = |normalized_tag| is_valid_dataset_tag(normalized_tag)),
    derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, AsRef, Display, Serialize, Deserialize)
)]
pub struct DatasetTag(String);

fn is_valid_dataset_tag(normalized_tag: &str) -> bool {
    normalized_tag.len() <= MAX_DATASET_TAG_LENGTH
        && normalized_tag
            .chars()
            .next()
            .is_some_and(|first_character| {
                first_character.is_ascii_lowercase() || first_character.is_ascii_digit()
            })
        && normalized_tag.chars().all(|character| {
            character.is_ascii_lowercase()
                || character.is_ascii_digit()
                || matches!(character, '-' | '_' | '.')
        })
}

impl DatasetTag {
    /// Parses one tag at the external-input boundary.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetTagParseError`] when the normalized value is blank,
    /// too long, or contains characters outside the documented tag alphabet.
    pub fn parse(raw_tag: &str) -> Result<Self, DatasetTagParseError> {
        let normalized_tag = raw_tag.trim().to_ascii_lowercase();
        Self::try_new(raw_tag.to_owned()).map_err(|_| DatasetTagParseError {
            raw_tag: raw_tag.to_owned(),
            reason: if normalized_tag.is_empty() {
                "must not be blank"
            } else if normalized_tag.len() > MAX_DATASET_TAG_LENGTH {
                "is longer than 64 bytes"
            } else if !normalized_tag
                .chars()
                .next()
                .is_some_and(|first_character| {
                    first_character.is_ascii_lowercase() || first_character.is_ascii_digit()
                })
            {
                "must start with a lowercase ASCII letter or digit"
            } else {
                "may contain only lowercase ASCII letters, digits, '-', '_', or '.'"
            },
        })
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        self.as_ref()
    }
}

impl TryFrom<String> for DatasetTag {
    type Error = DatasetTagParseError;

    fn try_from(raw_tag: String) -> Result<Self, Self::Error> {
        Self::parse(&raw_tag)
    }
}

impl From<DatasetTag> for String {
    fn from(tag: DatasetTag) -> Self {
        tag.into_inner()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("invalid dataset tag {raw_tag:?}: {reason}")]
pub struct DatasetTagParseError {
    raw_tag: String,
    reason: &'static str,
}

/// A registered dataset: the durable record keyed to the scope-specific
/// object-store index prefix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetRecord {
    /// Tenant that owns this catalog identity. Records serialized before
    /// tenancy was introduced are explicitly public.
    #[serde(default)]
    pub scope: DataScope,
    /// Slugified, de-duplicated dataset id (URL-safe).
    pub id: String,
    /// Canonical root of the `LeRobot` dataset: a local path or an object-store
    /// URI (`gs://…`). The de-duplication key.
    pub dataset_root: String,
    /// Registration time (Unix seconds). Older serialized records default to
    /// 0 and converge to the full shape on their next catalog write.
    #[serde(default)]
    pub created_at_unix_secs: u64,
    /// Small, sorted set of human curation tags. Older serialized records
    /// default to an empty set and gain the field on their next catalog write.
    #[serde(default)]
    pub tags: BTreeSet<DatasetTag>,
}

#[cfg(test)]
mod dataset_tag_tests {
    use super::*;

    #[test]
    fn dataset_tags_normalize_and_sort_as_a_set() {
        let tags: BTreeSet<DatasetTag> = [" rollout ", "train", "Rollout"]
            .into_iter()
            .map(|raw_tag| DatasetTag::parse(raw_tag).expect("valid tag"))
            .collect();
        assert_eq!(
            tags.iter().map(DatasetTag::as_str).collect::<Vec<_>>(),
            vec!["rollout", "train"]
        );
    }

    #[test]
    fn dataset_tags_reject_values_that_are_not_filter_safe() {
        for invalid_tag in ["", " needs review ", "-rollout", "café"] {
            assert!(DatasetTag::parse(invalid_tag).is_err(), "{invalid_tag:?}");
        }
    }
}

/// Job id (URL-safe). Deterministic per submission identity — see
/// [`workflow_id_for_submission`] — and doubles as the workflow id in the
/// production control plane.
pub type JobId = String;

/// What a job does. The concrete parameters live in [`JobSubmission::spec`];
/// this is only the discriminator used for routing and filtering.
///
/// The strum-derived strings match the serde wire values AND the durable
/// `ParetoJobKind` Temporal search attribute (pinned by tests in
/// `pareto-temporal`), so `serialize_all` here must stay `snake_case`.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Serialize,
    Deserialize,
    strum::EnumString,
    strum::IntoStaticStr,
    strum::VariantNames,
)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum JobKind {
    /// Acquire an immutable exact-file source selection into durable storage.
    Acquisition,
    /// Convert an acquired source selection into a durable dataset format.
    Conversion,
    /// Build (or rebuild) a dataset's index.
    Ingest,
    /// Export selected episodes of an indexed dataset.
    Export,
    /// Materialize one missing or stale derived artifact.
    Backfill,
}

/// Field of a serialized backfill job spec holding the operation
/// (`BackfillJobSpec::operation` in `pareto-server-core`, which this crate
/// cannot depend on). [`worker_class_for_job`] peeks into it to route the one
/// backfill artifact that needs encode GPUs; a guard test alongside the
/// executor asserts every canonical elaboration routes to the intended class.
const BACKFILL_SPEC_OPERATION_FIELD: &str = "operation";
/// Discriminator field of a serialized backfill operation (the serde tag of
/// `BackfillSpec` in `pareto-index-backfill`).
const BACKFILL_SPEC_ARTIFACT_FIELD: &str = "artifact";
/// The `BackfillSpec::Previews` discriminator value: the only backfill whose
/// execution transcodes video (NVDEC/NVENC) and therefore needs a media GPU.
const GPU_MEDIA_BACKFILL_ARTIFACT: &str = "previews";
/// Field of `ConversionJobSpec` holding the tagged converter specification.
const CONVERSION_SPEC_CONVERTER_FIELD: &str = "converter";
/// Serde discriminator inside `DatasetConverterSpec`.
const CONVERSION_SPEC_DISCRIMINATOR_FIELD: &str = "converter";
/// The only converter that decodes and encodes video through the GPU sidecar.
const GPU_MEDIA_CONVERTER: &str = "media_converter";

/// Worker capability class required to execute one submitted job.
///
/// Ingest always needs the warm embedding stack. Conversions and backfills are
/// heterogeneous, so their serialized domain discriminators select either a
/// media GPU or an ordinary CPU worker.
#[must_use]
pub fn worker_class_for_submission(submission: &JobSubmission) -> WorkerClass {
    worker_class_for_job(submission.kind, &submission.spec)
}

/// [`worker_class_for_submission`] over the raw `(kind, spec)` pair.
#[must_use]
pub fn worker_class_for_job(kind: JobKind, spec: &serde_json::Value) -> WorkerClass {
    match kind {
        JobKind::Ingest => WorkerClass::GpuEmbedding,
        JobKind::Conversion => match spec
            .get(CONVERSION_SPEC_CONVERTER_FIELD)
            .and_then(|converter| converter.get(CONVERSION_SPEC_DISCRIMINATOR_FIELD))
            .and_then(serde_json::Value::as_str)
        {
            Some(GPU_MEDIA_CONVERTER) => WorkerClass::GpuMedia,
            _ => WorkerClass::Cpu,
        },
        JobKind::Backfill => match spec
            .get(BACKFILL_SPEC_OPERATION_FIELD)
            .and_then(|operation| operation.get(BACKFILL_SPEC_ARTIFACT_FIELD))
            .and_then(serde_json::Value::as_str)
        {
            Some(GPU_MEDIA_BACKFILL_ARTIFACT) => WorkerClass::GpuMedia,
            _ => WorkerClass::Cpu,
        },
        JobKind::Acquisition | JobKind::Export => WorkerClass::Cpu,
    }
}

/// Capability-isolated worker classes; each polls its own task queue.
///
/// The fleet runs three shapes of machine: a warm GPU worker co-located with
/// the vLLM/SigLIP embedding stack, preemptible GPU workers that only decode
/// and encode media, and preemptible CPU-only workers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, strum::IntoStaticStr)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum WorkerClass {
    /// Warm (non-preemptible) GPU worker with the embedding model loaded:
    /// index builds.
    GpuEmbedding,
    /// Preemptible GPU worker for media processing (NVDEC/NVENC, GPU-sidecar
    /// scratch): video conversion and preview transcode backfills.
    GpuMedia,
    /// Preemptible CPU-only worker: acquisition (owns Hugging Face
    /// credentials), prepared-`LeRobot` normalization, export, and every
    /// non-transcode backfill.
    Cpu,
}

impl WorkerClass {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        self.into()
    }
}

/// Lifecycle of a job. `Queued`/`Running` are live; `Succeeded`/`Failed`/
/// `Cancelled` are terminal.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Serialize,
    Deserialize,
    strum::EnumString,
    strum::IntoStaticStr,
    strum::VariantNames,
)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum JobStatus {
    /// Accepted by the control plane, not yet claimed by a worker.
    Queued,
    /// Claimed by a worker and running.
    Running,
    /// Finished successfully; terminal.
    Succeeded,
    /// Failed; terminal. See [`JobView::error`].
    Failed,
    /// Cancelled before completion; terminal.
    Cancelled,
}

impl JobStatus {
    /// Whether this is a terminal state (no further transitions).
    #[must_use]
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
    }
}

/// Pareto's typed read-model projection of a Temporal Workflow Execution.
///
/// Temporal remains the authority for every transition. This projection keeps
/// state-specific metadata attached to the only lifecycle states where it is
/// meaningful, so consumers cannot infer cancellation or success from
/// unrelated optional fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ProjectedJobLifecycle {
    /// Accepted by the control plane, not yet claimed by a worker.
    Queued,
    /// Claimed by a worker and currently executing.
    Running {
        /// Execution attempt within the current run.
        attempts: u32,
        /// Latest progress snapshot, when the executor has reported one.
        progress: Option<serde_json::Value>,
        /// Why the previous attempt died, when the current attempt is a
        /// retry.
        last_attempt_failure: Option<String>,
    },
    /// Finished successfully.
    Succeeded {
        /// Execution attempts observed by the control-plane adapter.
        attempts: u32,
        /// Recorded terminal result, when available from the backend.
        result: Option<serde_json::Value>,
    },
    /// Failed or timed out.
    Failed {
        /// Execution attempts observed by the control-plane adapter.
        attempts: u32,
        /// Most specific available failure reason.
        error: Option<String>,
    },
    /// Cancelled or terminated before successful completion.
    Cancelled {
        /// Execution attempts observed by the control-plane adapter.
        attempts: u32,
    },
}

impl ProjectedJobLifecycle {
    /// Coarse lifecycle status used by filters and the stable public API.
    #[must_use]
    pub const fn status(&self) -> JobStatus {
        match self {
            Self::Queued => JobStatus::Queued,
            Self::Running { .. } => JobStatus::Running,
            Self::Succeeded { .. } => JobStatus::Succeeded,
            Self::Failed { .. } => JobStatus::Failed,
            Self::Cancelled { .. } => JobStatus::Cancelled,
        }
    }

    /// Execution attempts observed for the current run.
    #[must_use]
    pub const fn attempts(&self) -> u32 {
        match self {
            Self::Queued => 0,
            Self::Running { attempts, .. }
            | Self::Succeeded { attempts, .. }
            | Self::Failed { attempts, .. }
            | Self::Cancelled { attempts } => *attempts,
        }
    }

    /// Latest live progress or the successful terminal result.
    #[must_use]
    pub fn progress_or_result(&self) -> Option<&serde_json::Value> {
        match self {
            Self::Running { progress, .. } => progress.as_ref(),
            Self::Succeeded { result, .. } => result.as_ref(),
            Self::Queued | Self::Failed { .. } | Self::Cancelled { .. } => None,
        }
    }

    /// Terminal failure reason when this lifecycle is [`Self::Failed`];
    /// while [`Self::Running`], why the previous attempt died (absent unless
    /// the current attempt is a retry).
    #[must_use]
    pub fn error(&self) -> Option<&str> {
        match self {
            Self::Failed { error, .. } => error.as_deref(),
            Self::Running {
                last_attempt_failure,
                ..
            } => last_attempt_failure.as_deref(),
            Self::Queued | Self::Succeeded { .. } | Self::Cancelled { .. } => None,
        }
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;

    #[test]
    fn a_running_lifecycle_round_trips_with_its_tagged_wire_shape() {
        let running = ProjectedJobLifecycle::Running {
            attempts: 2,
            progress: Some(serde_json::json!({"frames_done": 5})),
            last_attempt_failure: Some("attempt 1 lost its worker".to_owned()),
        };
        let serialized = serde_json::to_value(&running).expect("lifecycle serializes");
        assert_eq!(
            serialized,
            serde_json::json!({
                "status": "running",
                "attempts": 2,
                "progress": {"frames_done": 5},
                "last_attempt_failure": "attempt 1 lost its worker",
            })
        );
        assert_eq!(
            serde_json::from_value::<ProjectedJobLifecycle>(serialized).expect("round-trip"),
            running
        );
    }
}

/// A job accepted at the API boundary, before the control plane starts it.
/// The `spec` is an opaque payload the server serializes (e.g. an ingest
/// request) and the executor deserializes — this crate never inspects it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobSubmission {
    /// Tenant-qualified dataset identity. Its flattened wire fields preserve
    /// legacy `scope`/`dataset_id` payloads; absent legacy scope is public.
    #[serde(flatten)]
    pub dataset: ScopedDatasetId,
    /// What the job does.
    pub kind: JobKind,
    /// Opaque, backend-agnostic parameters (server-defined shape).
    pub spec: serde_json::Value,
    /// Who requested the job (for audit/events).
    pub actor: String,
}

/// The recoverable outcomes of starting a job. Job ids are deterministic per
/// submission identity, so singleton kinds and duplicate submissions resolve
/// to [`Self::AlreadyExists`] instead of an error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobStartOutcome {
    /// A new execution was started under this id.
    Started(JobId),
    /// An execution with the same identity already exists (live for singleton
    /// kinds; live-or-succeeded for backfills). Callers adopt its id.
    AlreadyExists { existing_job_id: JobId },
}

impl JobStartOutcome {
    /// The id of the execution that now represents this submission, whether it
    /// was freshly started or adopted.
    #[must_use]
    pub fn job_id(&self) -> &str {
        match self {
            Self::Started(job_id) => job_id,
            Self::AlreadyExists { existing_job_id } => existing_job_id,
        }
    }
}

/// Read-model projection of one job (the latest run of its id).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobView {
    /// Tenant-qualified dataset identity. Its flattened wire fields preserve
    /// legacy `scope`/`dataset_id` payloads; absent legacy scope is public.
    #[serde(flatten)]
    pub dataset: ScopedDatasetId,
    /// Job id (the workflow id in the production control plane).
    pub id: JobId,
    /// What the job does.
    pub kind: JobKind,
    /// Opaque parameters. `Value::Null` for the brief window between start and
    /// the control plane recording the submission (production: the workflow's
    /// first task upserts it onto the memo).
    pub spec: serde_json::Value,
    /// Typed projection of the current lifecycle and its state-specific data.
    pub lifecycle: ProjectedJobLifecycle,
    /// Latest run id, when known (absent from bare visibility listings).
    pub run_id: Option<String>,
    /// The build directory the job works in, when the job has recorded one
    /// (staged ingests memo their content-addressed directory after
    /// planning). `None` for kinds without one or before the plan lands.
    pub build_dir: Option<String>,
    /// Who requested the job.
    pub actor: String,
    /// Start time of the latest run (Unix seconds).
    pub created_at_unix_secs: u64,
    /// Last observed change (Unix seconds).
    pub updated_at_unix_secs: u64,
}

impl JobView {
    /// Coarse lifecycle status used by list filters and API projections.
    #[must_use]
    pub const fn status(&self) -> JobStatus {
        self.lifecycle.status()
    }

    /// Execution attempts observed for the current run.
    #[must_use]
    pub const fn attempts(&self) -> u32 {
        self.lifecycle.attempts()
    }

    /// Latest live progress or the successful terminal result.
    #[must_use]
    pub fn progress_or_result(&self) -> Option<&serde_json::Value> {
        self.lifecycle.progress_or_result()
    }

    /// Failure reason when the projected lifecycle is failed.
    #[must_use]
    pub fn error(&self) -> Option<&str> {
        self.lifecycle.error()
    }
}

/// Dataset dimension of a job list query. A specific dataset carries its
/// scope, so a caller cannot accidentally combine an id with another tenant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobDatasetSelection {
    AllInScope(DataScope),
    One(ScopedDatasetId),
}

impl Default for JobDatasetSelection {
    fn default() -> Self {
        Self::AllInScope(DataScope::Public)
    }
}

impl JobDatasetSelection {
    #[must_use]
    pub const fn scope(&self) -> &DataScope {
        match self {
            Self::AllInScope(scope) => scope,
            Self::One(scoped_dataset_id) => &scoped_dataset_id.scope,
        }
    }

    #[must_use]
    pub const fn dataset_id(&self) -> Option<&DatasetId> {
        match self {
            Self::AllInScope(_) => None,
            Self::One(scoped_dataset_id) => Some(&scoped_dataset_id.dataset_id),
        }
    }
}

/// Filter for [`crate::JobControlPlane::list_jobs`]. Absent non-dataset fields
/// do not constrain.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct JobListFilter {
    /// All jobs in one scope or one tenant-qualified dataset.
    pub dataset_selection: JobDatasetSelection,
    /// Only jobs of this kind.
    pub kind: Option<JobKind>,
    /// Only jobs in this state.
    pub status: Option<JobStatus>,
}

/// The deterministic job (= workflow) id for one submission. Shared by the
/// production Temporal adapter and the in-memory fake so their admission
/// semantics cannot diverge:
///
/// - Singleton kinds (ingest, acquisition, conversion) key on the dataset, so
///   one live execution per dataset per kind is enforced by id conflict.
///   Parallelism happens INSIDE the staged workflow (chunk activities fan
///   across the class task queue), never through child jobs with derived ids.
/// - Backfills key on the dataset plus a canonical hash of the spec, so the
///   post-ingest fan-out dedupes identical operations by id (a re-delivered
///   fan-out re-proposes the same ids).
/// - Exports are never deduplicated: each submission gets a unique id.
#[must_use]
pub fn workflow_id_for_submission(submission: &JobSubmission) -> JobId {
    let scoped_dataset_key = submission.dataset.durable_key();
    match submission.kind {
        JobKind::Ingest => format!("ingest-{scoped_dataset_key}"),
        JobKind::Acquisition => format!("acquisition-{scoped_dataset_key}"),
        JobKind::Conversion => format!("conversion-{scoped_dataset_key}"),
        JobKind::Export => format!("export-{}", uuid::Uuid::new_v4()),
        JobKind::Backfill => format!(
            "backfill-{}-{}",
            scoped_dataset_key,
            canonical_spec_hash(&submission.spec)
        ),
    }
}

/// First 16 hex characters of the SHA-256 of the spec's canonical JSON.
/// `serde_json` serializes object keys sorted (`BTreeMap` backing), so
/// structurally equal specs hash identically regardless of construction order;
/// see the guard test below.
pub fn canonical_spec_hash(spec: &serde_json::Value) -> String {
    use sha2::Digest;
    let canonical_json = serde_json::to_string(spec).unwrap_or_default();
    let digest = sha2::Sha256::digest(canonical_json.as_bytes());
    let mut hash_prefix = String::with_capacity(16);
    for byte in &digest[..8] {
        use std::fmt::Write;
        let _ = write!(hash_prefix, "{byte:02x}");
    }
    hash_prefix
}

#[cfg(test)]
mod workflow_id_tests {
    use super::*;

    fn submission(kind: JobKind, spec: serde_json::Value) -> JobSubmission {
        JobSubmission {
            dataset: ScopedDatasetId::parse(DataScope::Public, "folding")
                .expect("valid scoped dataset id"),
            kind,
            spec,
            actor: "test".to_owned(),
        }
    }

    #[test]
    fn singleton_kinds_key_on_the_dataset_alone() {
        let first =
            workflow_id_for_submission(&submission(JobKind::Ingest, serde_json::json!({"a": 1})));
        let second =
            workflow_id_for_submission(&submission(JobKind::Ingest, serde_json::json!({"b": 2})));
        assert_eq!(first, "ingest-folding");
        assert_eq!(first, second, "spec must not influence singleton identity");
    }

    #[test]
    fn organization_workflow_ids_are_scoped_while_public_ids_are_unchanged() {
        let public_submission = submission(JobKind::Ingest, serde_json::json!({}));
        let mut organization_submission = public_submission.clone();
        organization_submission.dataset = ScopedDatasetId::parse(
            DataScope::Organization {
                organization_id: pareto_api_types::OrganizationId::parse("org_robotics")
                    .expect("valid organization id"),
            },
            "folding",
        )
        .expect("valid scoped dataset id");

        assert_eq!(
            workflow_id_for_submission(&public_submission),
            "ingest-folding"
        );
        assert_eq!(
            workflow_id_for_submission(&organization_submission),
            "ingest-organization/org_robotics/folding"
        );
    }

    #[test]
    fn legacy_job_submissions_deserialize_as_public() {
        let submission: JobSubmission = serde_json::from_value(serde_json::json!({
            "kind": "ingest",
            "dataset_id": "folding",
            "spec": {},
            "actor": "legacy"
        }))
        .expect("legacy submission deserializes");

        assert_eq!(submission.dataset.scope, DataScope::Public);
        assert_eq!(workflow_id_for_submission(&submission), "ingest-folding");
    }

    #[test]
    fn backfill_ids_hash_structurally_equal_specs_identically() {
        // Construct the same object with different insertion orders; the
        // canonical hash must not depend on it. This test fails loudly if the
        // workspace ever enables serde_json's `preserve_order` feature.
        let mut forward = serde_json::Map::new();
        forward.insert("artifact".to_owned(), serde_json::json!("previews"));
        forward.insert("scope".to_owned(), serde_json::json!("all"));
        let mut reverse = serde_json::Map::new();
        reverse.insert("scope".to_owned(), serde_json::json!("all"));
        reverse.insert("artifact".to_owned(), serde_json::json!("previews"));

        let forward_id = workflow_id_for_submission(&submission(
            JobKind::Backfill,
            serde_json::Value::Object(forward),
        ));
        let reverse_id = workflow_id_for_submission(&submission(
            JobKind::Backfill,
            serde_json::Value::Object(reverse),
        ));
        assert_eq!(forward_id, reverse_id);
        assert!(forward_id.starts_with("backfill-folding-"));

        let different_id = workflow_id_for_submission(&submission(
            JobKind::Backfill,
            serde_json::json!({"artifact": "rrd"}),
        ));
        assert_ne!(forward_id, different_id);
    }

    #[test]
    fn singleton_kinds_key_their_id_on_the_dataset_alone() {
        for (kind, singleton_id) in [
            (JobKind::Ingest, "ingest-folding"),
            (JobKind::Acquisition, "acquisition-folding"),
            (JobKind::Conversion, "conversion-folding"),
        ] {
            let id = workflow_id_for_submission(&submission(
                kind,
                serde_json::json!({"path": "gs://x"}),
            ));
            assert_eq!(id, singleton_id);
        }
    }

    #[test]
    fn export_ids_are_unique_per_submission() {
        let spec = serde_json::json!({"dest": "/tmp/out"});
        let first = workflow_id_for_submission(&submission(JobKind::Export, spec.clone()));
        let second = workflow_id_for_submission(&submission(JobKind::Export, spec));
        assert_ne!(first, second);
        assert!(first.starts_with("export-"));
    }

    #[test]
    fn job_kinds_route_to_their_capability_class() {
        let empty_spec = serde_json::json!({});
        assert_eq!(
            worker_class_for_job(JobKind::Ingest, &empty_spec),
            WorkerClass::GpuEmbedding
        );
        assert_eq!(
            worker_class_for_job(JobKind::Acquisition, &empty_spec),
            WorkerClass::Cpu
        );
        assert_eq!(
            worker_class_for_job(JobKind::Export, &empty_spec),
            WorkerClass::Cpu
        );
    }

    #[test]
    fn conversion_routing_sends_only_the_gpu_media_converter_to_the_media_gpu() {
        let gpu_media_conversion_spec = serde_json::json!({
            "converter": {
                "converter": "media_converter",
                "parameters": {}
            }
        });
        assert_eq!(
            worker_class_for_job(JobKind::Conversion, &gpu_media_conversion_spec),
            WorkerClass::GpuMedia
        );

        let prepared_lerobot_spec = serde_json::json!({
            "converter": {
                "converter": "prepared_lerobot_subset",
                "parameters": {"dataset": {"dataset": "robot_dataset"}}
            }
        });
        assert_eq!(
            worker_class_for_job(JobKind::Conversion, &prepared_lerobot_spec),
            WorkerClass::Cpu
        );
        assert_eq!(
            worker_class_for_job(JobKind::Conversion, &serde_json::json!({})),
            WorkerClass::Cpu
        );
    }

    #[test]
    fn backfill_routing_sends_only_preview_transcodes_to_the_media_gpu() {
        let preview_transcode_spec =
            serde_json::json!({"operation": {"artifact": "previews", "scope": "all"}});
        assert_eq!(
            worker_class_for_job(JobKind::Backfill, &preview_transcode_spec),
            WorkerClass::GpuMedia
        );
        let rrd_spec = serde_json::json!({"operation": {"artifact": "rrd"}});
        assert_eq!(
            worker_class_for_job(JobKind::Backfill, &rrd_spec),
            WorkerClass::Cpu,
        );
        // A spec whose shape this routing does not recognize is CPU work: the
        // CPU queue is the only class with no special hardware to waste.
        assert_eq!(
            worker_class_for_job(JobKind::Backfill, &serde_json::json!({})),
            WorkerClass::Cpu
        );
    }
}
