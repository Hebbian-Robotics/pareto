//! The control-plane ports: [`Catalog`] and [`JobControlPlane`].

use std::collections::BTreeSet;

use async_trait::async_trait;
use pareto_api_types::{DataScope, ScopedDatasetId};

use crate::domain::{
    DatasetRecord, DatasetTag, JobId, JobListFilter, JobStartOutcome, JobSubmission, JobView,
};

/// The recoverable outcomes of atomically registering a dataset root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DatasetRegistrationOutcome {
    /// The root is registered under this record. The record may have been
    /// inserted by this call or returned from an earlier idempotent
    /// registration of the same root.
    Registered(DatasetRecord),
    /// The proposed id belongs to another root. Callers may choose another id
    /// and retry without overwriting the existing dataset's identity.
    DatasetIdConflict {
        /// The record that already owns the proposed id.
        existing_record: DatasetRecord,
    },
}

/// A control-plane failure. Backends map their own errors (sqlx, Temporal, I/O)
/// into this contextual type. Expected outcomes (a missing job on read, an
/// already-existing execution on start) are modeled on the success side.
#[derive(Debug, thiserror::Error)]
pub enum JobsError {
    /// The requested operation targets a job that does not exist.
    #[error("no such job: {0:?}")]
    JobNotFound(JobId),
    /// A backend (database, orchestration service, serialization) failure.
    #[error("job backend error: {0}")]
    Backend(String),
}

/// The dataset catalog — a durable map from a stable dataset id to its raw
/// dataset root.
#[async_trait]
pub trait Catalog: Send + Sync {
    /// Atomically registers `proposed_record` without changing any existing
    /// id-to-root mapping. Re-registering the same root is idempotent; an id
    /// owned by a different root is returned as a recoverable conflict.
    async fn register_dataset(
        &self,
        proposed_record: DatasetRecord,
    ) -> Result<DatasetRegistrationOutcome, JobsError>;

    /// Atomically replaces the tags of the dataset with `id`, returning the
    /// updated record or `None` when it does not exist. Its id, root, and
    /// registration timestamp remain unchanged.
    async fn replace_dataset_tags(
        &self,
        dataset: &ScopedDatasetId,
        tags: BTreeSet<DatasetTag>,
    ) -> Result<Option<DatasetRecord>, JobsError>;

    /// Atomically removes the dataset with `id`, returning the removed record
    /// or `None` when it does not exist. Only the id-to-root registration is
    /// deleted: index builds and dataset artifacts on storage are untouched,
    /// so a dataset with a surviving complete index can be re-adopted later
    /// via attachment.
    async fn delete_dataset(
        &self,
        dataset: &ScopedDatasetId,
    ) -> Result<Option<DatasetRecord>, JobsError>;

    /// Returns the dataset with `id`, or `None`.
    async fn get_dataset(
        &self,
        dataset: &ScopedDatasetId,
    ) -> Result<Option<DatasetRecord>, JobsError>;

    /// Returns the dataset whose `dataset_root` equals `dataset_root`, or `None`.
    /// Used to de-duplicate registration by canonical root.
    async fn find_dataset_by_root(
        &self,
        scope: &DataScope,
        dataset_root: &str,
    ) -> Result<Option<DatasetRecord>, JobsError>;

    /// All registered datasets, in a stable order (registration order).
    async fn list_datasets(&self, scope: &DataScope) -> Result<Vec<DatasetRecord>, JobsError>;

    /// All registered datasets across scopes, for scope-aware startup warmup.
    async fn list_all_datasets(&self) -> Result<Vec<DatasetRecord>, JobsError>;
}

/// The job control plane: one backend owns delivery, execution state,
/// progress, and results. In production this is Temporal (a job IS a workflow;
/// the workflow id is the job id); tests use an in-memory fake.
///
/// Starting a job is a single atomic operation — there is no separate
/// create-record-then-dispatch edge to reconcile. Job ids are deterministic
/// per submission identity ([`crate::workflow_id_for_submission`]), which is
/// how singleton admission and fan-out dedupe are enforced.
#[async_trait]
pub trait JobControlPlane: Send + Sync {
    /// Starts one durable job, or reports the execution that already
    /// represents this submission (live singleton kinds; live-or-succeeded
    /// backfills).
    async fn start_job(&self, submission: JobSubmission) -> Result<JobStartOutcome, JobsError>;

    /// The latest view of the job with `id`, or `None` when it does not exist
    /// (or has aged out of the backend's retention window).
    async fn get_job(&self, id: &str) -> Result<Option<JobView>, JobsError>;

    /// Jobs matching `filter`, newest first, bounded by the backend's
    /// retention window.
    async fn list_jobs(&self, filter: JobListFilter) -> Result<Vec<JobView>, JobsError>;

    /// Requests cancellation of a live job. Cancelling a terminal job is an
    /// idempotent no-op; an unknown id is [`JobsError::JobNotFound`].
    async fn cancel_job(&self, id: &str) -> Result<(), JobsError>;
}
