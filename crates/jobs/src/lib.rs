//! Durable dataset jobs and the dataset catalog — the control-plane substrate
//! that lets ingestion run OUTSIDE the serving process, survive restarts, and
//! resume after a crash.
//!
//! # Ports and adapters
//!
//! This crate defines only PORTS (traits) and their domain types, plus an
//! in-memory adapter. The design goal is that the server's business logic and
//! the worker handler depend on these traits, never on a specific backend, so:
//!
//! - the **default test suite** injects the in-memory adapters and needs no
//!   database; Postgres and Temporal wiring stays thin and is exercised
//!   operationally rather than duplicated in repository end-to-end tests;
//! - the **Postgres + Temporal** adapters (added separately) can be swapped in for
//!   production, or replaced later with another backend, without touching
//!   callers.
//!
//! The two ports are deliberately small and orthogonal:
//!
//! - [`Catalog`] — the dataset catalog (Postgres in production).
//! - [`JobControlPlane`] — delivery, execution state, progress, and results in
//!   ONE backend. In production a job IS a Temporal workflow (workflow id =
//!   job id from [`workflow_id_for_submission`]); starting a job is a single
//!   atomic operation with no create-then-dispatch edge to reconcile.
//!
//! [`execution`] defines the transport-agnostic executor contract, so the
//! production Temporal worker and the in-memory test control plane drive the
//! same executor code.
//!
//! Job `spec` and `progress` are opaque [`serde_json::Value`] so this crate
//! carries no dependency on the concrete ingest/export/backfill shapes — the
//! server owns those types and (de)serializes them at the boundary.

mod domain;
pub mod execution;
mod memory;
mod ports;

pub use domain::{
    DatasetRecord, DatasetTag, DatasetTagParseError, JobDatasetSelection, JobId, JobKind,
    JobListFilter, JobStartOutcome, JobStatus, JobSubmission, JobView, MAX_DATASET_TAG_LENGTH,
    ProjectedJobLifecycle, WorkerClass, canonical_spec_hash, worker_class_for_job,
    worker_class_for_submission, workflow_id_for_submission,
};
pub use execution::{
    FailureRetry, JobCancellationRequestOutcome, JobCancellationSignal, JobExecutionFailure,
    JobExecutionFuture, JobExecutionRequest, JobExecutor, JobProgressReporter, StagedChunkRange,
    StagedChunkSummary, StagedPlanSummary, StagedStep, StagedStepExecutor, StagedStepRequest,
};
pub use memory::{InMemoryCatalog, InMemoryJobControlPlane};
pub use ports::{Catalog, DatasetRegistrationOutcome, JobControlPlane, JobsError};
