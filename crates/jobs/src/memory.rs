//! In-memory adapters for the control-plane ports.
//!
//! These are test doubles for the default database-free test suite. Production
//! uses the Postgres catalog and the Temporal job control plane. State lives
//! behind `std` locks; no lock is ever held across an `.await` (every
//! operation is synchronous once inside), so they are safe under the async
//! traits.

use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock, Weak};
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use pareto_api_types::DataScope;

use crate::domain::{
    DatasetRecord, DatasetTag, JobKind, JobListFilter, JobStartOutcome, JobStatus, JobSubmission,
    JobView, ProjectedJobLifecycle, workflow_id_for_submission,
};
use crate::execution::{FailureRetry, JobExecutionRequest, JobExecutor, JobProgressReporter};
use crate::ports::{Catalog, DatasetRegistrationOutcome, JobControlPlane, JobsError};

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// In-memory [`Catalog`]: datasets in registration order.
#[derive(Default)]
pub struct InMemoryCatalog {
    datasets: RwLock<Vec<DatasetRecord>>,
}

impl InMemoryCatalog {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a test catalog containing explicit fixture records.
    #[must_use]
    pub fn with_records(dataset_records: impl IntoIterator<Item = DatasetRecord>) -> Self {
        Self {
            datasets: RwLock::new(dataset_records.into_iter().collect()),
        }
    }
}

#[async_trait]
impl Catalog for InMemoryCatalog {
    async fn register_dataset(
        &self,
        proposed_record: DatasetRecord,
    ) -> Result<DatasetRegistrationOutcome, JobsError> {
        let mut datasets = self
            .datasets
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(existing_record) = datasets.iter().find(|entry| {
            entry.scope == proposed_record.scope
                && entry.dataset_root == proposed_record.dataset_root
        }) {
            return Ok(DatasetRegistrationOutcome::Registered(
                existing_record.clone(),
            ));
        }
        if let Some(existing_record) = datasets
            .iter()
            .find(|entry| entry.scope == proposed_record.scope && entry.id == proposed_record.id)
        {
            return Ok(DatasetRegistrationOutcome::DatasetIdConflict {
                existing_record: existing_record.clone(),
            });
        }
        datasets.push(proposed_record.clone());
        Ok(DatasetRegistrationOutcome::Registered(proposed_record))
    }

    async fn replace_dataset_tags(
        &self,
        dataset: &pareto_api_types::ScopedDatasetId,
        tags: std::collections::BTreeSet<DatasetTag>,
    ) -> Result<Option<DatasetRecord>, JobsError> {
        let mut datasets = self
            .datasets
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(existing_record) = datasets
            .iter_mut()
            .find(|entry| entry.scope == dataset.scope && entry.id == dataset.dataset_id.as_str())
        else {
            return Ok(None);
        };
        existing_record.tags = tags;
        Ok(Some(existing_record.clone()))
    }

    async fn delete_dataset(
        &self,
        dataset: &pareto_api_types::ScopedDatasetId,
    ) -> Result<Option<DatasetRecord>, JobsError> {
        let mut datasets = self
            .datasets
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(record_position) = datasets.iter().position(|entry| {
            entry.scope == dataset.scope && entry.id == dataset.dataset_id.as_str()
        }) else {
            return Ok(None);
        };
        Ok(Some(datasets.remove(record_position)))
    }

    async fn get_dataset(
        &self,
        dataset: &pareto_api_types::ScopedDatasetId,
    ) -> Result<Option<DatasetRecord>, JobsError> {
        Ok(self
            .datasets
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .find(|entry| entry.scope == dataset.scope && entry.id == dataset.dataset_id.as_str())
            .cloned())
    }

    async fn find_dataset_by_root(
        &self,
        scope: &DataScope,
        dataset_root: &str,
    ) -> Result<Option<DatasetRecord>, JobsError> {
        Ok(self
            .datasets
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .find(|entry| &entry.scope == scope && entry.dataset_root == dataset_root)
            .cloned())
    }

    async fn list_datasets(&self, scope: &DataScope) -> Result<Vec<DatasetRecord>, JobsError> {
        Ok(self
            .datasets
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|entry| &entry.scope == scope)
            .cloned()
            .collect())
    }

    async fn list_all_datasets(&self) -> Result<Vec<DatasetRecord>, JobsError> {
        Ok(self
            .datasets
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone())
    }
}

#[cfg(test)]
mod catalog_scope_tests {
    use std::collections::BTreeSet;

    use pareto_api_types::OrganizationId;

    use super::*;

    fn dataset_record(scope: DataScope) -> DatasetRecord {
        DatasetRecord {
            scope,
            id: "folding".to_owned(),
            dataset_root: "/datasets/folding".to_owned(),
            created_at_unix_secs: 1,
            tags: BTreeSet::new(),
        }
    }

    fn scoped_dataset(scope: DataScope) -> pareto_api_types::ScopedDatasetId {
        pareto_api_types::ScopedDatasetId::parse(scope, "folding").expect("valid dataset id")
    }

    #[tokio::test]
    async fn catalog_identity_roots_mutation_and_deletion_are_scope_isolated() {
        let catalog = InMemoryCatalog::new();
        let public_scope = DataScope::Public;
        let organization_scope = DataScope::Organization {
            organization_id: OrganizationId::parse("org_robotics").expect("valid organization id"),
        };

        let public_record = dataset_record(public_scope.clone());
        let organization_record = dataset_record(organization_scope.clone());
        let public_dataset = scoped_dataset(public_scope.clone());
        let organization_dataset = scoped_dataset(organization_scope.clone());
        assert!(matches!(
            catalog
                .register_dataset(public_record.clone())
                .await
                .expect("register public dataset"),
            DatasetRegistrationOutcome::Registered(_)
        ));
        assert!(matches!(
            catalog
                .register_dataset(organization_record.clone())
                .await
                .expect("register organization dataset"),
            DatasetRegistrationOutcome::Registered(_)
        ));

        assert_eq!(
            catalog
                .get_dataset(&public_dataset)
                .await
                .expect("lookup public dataset"),
            Some(public_record.clone())
        );
        assert_eq!(
            catalog
                .find_dataset_by_root(&organization_scope, "/datasets/folding")
                .await
                .expect("lookup organization root"),
            Some(organization_record.clone())
        );

        let organization_tags =
            BTreeSet::from([DatasetTag::parse("private").expect("valid dataset tag")]);
        catalog
            .replace_dataset_tags(&organization_dataset, organization_tags.clone())
            .await
            .expect("tag organization dataset");
        assert_eq!(
            catalog
                .get_dataset(&public_dataset)
                .await
                .expect("lookup public dataset")
                .expect("public record")
                .tags,
            BTreeSet::new()
        );
        assert_eq!(
            catalog
                .get_dataset(&organization_dataset)
                .await
                .expect("lookup organization dataset")
                .expect("organization record")
                .tags,
            organization_tags
        );

        catalog
            .delete_dataset(&organization_dataset)
            .await
            .expect("delete organization dataset");
        assert!(
            catalog
                .get_dataset(&organization_dataset)
                .await
                .expect("lookup deleted organization dataset")
                .is_none()
        );
        assert_eq!(
            catalog
                .get_dataset(&public_dataset)
                .await
                .expect("lookup surviving public dataset"),
            Some(public_record)
        );
    }
}

// ---------------------------------------------------------------------------
// Job control plane
// ---------------------------------------------------------------------------

/// Redelivery budget of the fake for [`FailureRetry::Transient`] failures —
/// deliberately tiny so tests exercising retries stay fast.
const FAKE_TRANSIENT_ATTEMPT_BUDGET: u32 = 3;

/// One tracked execution: the projected view plus the bookkeeping the fake
/// needs to enforce admission and run the bound executor.
struct FakeJob {
    view: JobView,
    submission: JobSubmission,
    /// Start order across ALL jobs and runs; newest-first list ordering.
    sequence: u64,
    /// Increments per run of this id.
    run_counter: u64,
}

/// In-memory [`JobControlPlane`] mirroring the production admission semantics:
/// deterministic ids from [`workflow_id_for_submission`], singleton kinds
/// conflict while live, backfills also conflict after success, and a terminal
/// id restarts as a fresh run.
///
/// Constructed bare, started jobs sit `Queued` until a test drives them
/// through the `#[doc(hidden)]` mutators. With [`Self::bind_executor`], every
/// started job runs the executor in a background task — the integration
/// harness binds the REAL server executor here.
pub struct InMemoryJobControlPlane {
    jobs: Mutex<Vec<FakeJob>>,
    executor: RwLock<Option<JobExecutor>>,
    next_sequence: AtomicU64,
    weak_self: Weak<Self>,
}

impl InMemoryJobControlPlane {
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new_cyclic(|weak_self| Self {
            jobs: Mutex::new(Vec::new()),
            executor: RwLock::new(None),
            next_sequence: AtomicU64::new(0),
            weak_self: weak_self.clone(),
        })
    }

    /// Binds the executor that runs every subsequently started job in a
    /// background task. Bound after construction because the executor
    /// typically closes over state that itself owns this control plane.
    pub fn bind_executor(&self, executor: JobExecutor) {
        *self
            .executor
            .write()
            .unwrap_or_else(PoisonError::into_inner) = Some(executor);
    }

    fn next_sequence(&self) -> u64 {
        self.next_sequence.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn with_job<T>(&self, id: &str, apply: impl FnOnce(&mut FakeJob) -> T) -> Option<T> {
        let mut jobs = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
        jobs.iter_mut().find(|job| job.view.id == id).map(apply)
    }

    fn run_id_for(counter: u64) -> String {
        format!("run-{counter}")
    }

    fn spawn_bound_executor(&self, job_id: &str) {
        let executor = self
            .executor
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let Some(executor) = executor else {
            return;
        };
        let Some(control_plane) = self.weak_self.upgrade() else {
            return;
        };
        let Some(request_template) = self.with_job(job_id, |job| JobExecutionRequest {
            dataset: job.view.dataset.clone(),
            job_id: job.view.id.clone(),
            run_id: job.view.run_id.clone().unwrap_or_default(),
            kind: job.view.kind,
            spec: job.submission.spec.clone(),
            actor: job.submission.actor.clone(),
            attempt_number: NonZeroU32::MIN,
            prior_progress: None,
        }) else {
            return;
        };
        tokio::spawn(async move {
            control_plane
                .drive_executor(executor, request_template)
                .await;
        });
    }

    /// Runs the bound executor to a terminal outcome, mirroring production
    /// delivery semantics: transient failures redeliver (bounded here),
    /// business failures are terminal on their attempt, and a run that was
    /// cancelled or superseded underneath never writes its stale outcome.
    async fn drive_executor(
        self: Arc<Self>,
        executor: JobExecutor,
        request_template: JobExecutionRequest,
    ) {
        let run_id = request_template.run_id.clone();
        for attempt in 1..=FAKE_TRANSIENT_ATTEMPT_BUDGET {
            let attempt_number = NonZeroU32::new(attempt).expect("attempt numbers start at one");
            let prior_progress = self.with_job(&request_template.job_id, |job| {
                job.view.progress_or_result().cloned()
            });
            let claimed = self.claim_run(&request_template.job_id, &run_id, attempt);
            if !claimed {
                return;
            }
            let reporter: Arc<dyn JobProgressReporter> = Arc::new(FakeProgressReporter {
                control_plane: Arc::clone(&self),
                job_id: request_template.job_id.clone(),
                run_id: run_id.clone(),
            });
            let request = JobExecutionRequest {
                attempt_number,
                prior_progress: prior_progress.flatten(),
                ..request_template.clone()
            };
            match executor(request, reporter).await {
                Ok(result) => {
                    self.finish_run(&request_template.job_id, &run_id, Ok(result));
                    return;
                }
                Err(failure) if failure.retry == FailureRetry::BusinessTerminal => {
                    self.finish_run(&request_template.job_id, &run_id, Err(failure.message));
                    return;
                }
                Err(transient_failure) => {
                    if attempt == FAKE_TRANSIENT_ATTEMPT_BUDGET {
                        self.finish_run(
                            &request_template.job_id,
                            &run_id,
                            Err(transient_failure.message),
                        );
                        return;
                    }
                }
            }
        }
    }

    /// Marks the run running for `attempt`; refuses when the run was
    /// cancelled/superseded (stale task).
    fn claim_run(&self, job_id: &str, run_id: &str, attempt: u32) -> bool {
        self.with_job(job_id, |job| {
            if job.view.run_id.as_deref() != Some(run_id) || job.view.status().is_terminal() {
                return false;
            }
            let prior_progress = job.view.progress_or_result().cloned();
            job.view.lifecycle = ProjectedJobLifecycle::Running {
                attempts: attempt,
                progress: prior_progress,
                // The fake does not model per-attempt failure causes.
                last_attempt_failure: None,
            };
            job.view.updated_at_unix_secs = now_unix_secs();
            true
        })
        .unwrap_or(false)
    }

    fn finish_run(&self, job_id: &str, run_id: &str, outcome: Result<serde_json::Value, String>) {
        self.with_job(job_id, |job| {
            if job.view.run_id.as_deref() != Some(run_id) || job.view.status().is_terminal() {
                return;
            }
            let attempts = job.view.attempts();
            match outcome {
                Ok(result) => {
                    job.view.lifecycle = ProjectedJobLifecycle::Succeeded {
                        attempts,
                        result: Some(result),
                    };
                }
                Err(message) => {
                    job.view.lifecycle = ProjectedJobLifecycle::Failed {
                        attempts,
                        error: Some(message),
                    };
                }
            }
            job.view.updated_at_unix_secs = now_unix_secs();
        });
    }

    fn record_run_progress(&self, job_id: &str, run_id: &str, snapshot: serde_json::Value) {
        self.with_job(job_id, |job| {
            if job.view.run_id.as_deref() != Some(run_id) || job.view.status().is_terminal() {
                return;
            }
            if let ProjectedJobLifecycle::Running { progress, .. } = &mut job.view.lifecycle {
                *progress = Some(snapshot);
            }
            job.view.updated_at_unix_secs = now_unix_secs();
        });
    }

    // -- test mutators --------------------------------------------------
    // Handler/state tests fabricate job states directly instead of running an
    // executor. Hidden from docs: not part of the port contract.

    /// Inserts (or replaces) a fully specified view; the submission spec/actor
    /// mirror the view.
    #[doc(hidden)]
    pub fn upsert_view(&self, view: JobView) {
        let sequence = self.next_sequence();
        let mut jobs = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
        let submission = JobSubmission {
            dataset: view.dataset.clone(),
            kind: view.kind,
            spec: view.spec.clone(),
            actor: view.actor.clone(),
        };
        if let Some(existing) = jobs.iter_mut().find(|job| job.view.id == view.id) {
            existing.view = view;
            existing.submission = submission;
            existing.sequence = sequence;
        } else {
            jobs.push(FakeJob {
                view,
                submission,
                sequence,
                run_counter: 1,
            });
        }
    }

    #[doc(hidden)]
    pub fn set_running(&self, id: &str, attempt: u32) {
        self.with_job(id, |job| {
            let prior_progress = job.view.progress_or_result().cloned();
            job.view.lifecycle = ProjectedJobLifecycle::Running {
                attempts: attempt,
                progress: prior_progress,
                last_attempt_failure: None,
            };
            job.view.updated_at_unix_secs = now_unix_secs();
        });
    }

    #[doc(hidden)]
    pub fn record_progress(&self, id: &str, snapshot: serde_json::Value) {
        self.with_job(id, |job| {
            if let ProjectedJobLifecycle::Running { progress, .. } = &mut job.view.lifecycle {
                *progress = Some(snapshot);
            }
            job.view.updated_at_unix_secs = now_unix_secs();
        });
    }

    #[doc(hidden)]
    pub fn complete(&self, id: &str, result: serde_json::Value) {
        self.with_job(id, |job| {
            let attempts = job.view.attempts();
            job.view.lifecycle = ProjectedJobLifecycle::Succeeded {
                attempts,
                result: Some(result),
            };
            job.view.updated_at_unix_secs = now_unix_secs();
        });
    }

    #[doc(hidden)]
    pub fn fail(&self, id: &str, error: impl Into<String>) {
        self.with_job(id, |job| {
            let attempts = job.view.attempts();
            job.view.lifecycle = ProjectedJobLifecycle::Failed {
                attempts,
                error: Some(error.into()),
            };
            job.view.updated_at_unix_secs = now_unix_secs();
        });
    }
}

struct FakeProgressReporter {
    control_plane: Arc<InMemoryJobControlPlane>,
    job_id: String,
    run_id: String,
}

impl JobProgressReporter for FakeProgressReporter {
    fn record_progress(&self, snapshot: serde_json::Value) {
        self.control_plane
            .record_run_progress(&self.job_id, &self.run_id, snapshot);
    }
}

impl InMemoryJobControlPlane {
    /// Admits `submission` under `job_id` with the production semantics:
    /// live singletons (and succeeded backfills) already exist; a terminal
    /// id restarts as a fresh queued run. Does NOT spawn an executor.
    fn admit_run(&self, job_id: &str, submission: &JobSubmission) -> JobStartOutcome {
        let mut jobs = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(existing) = jobs.iter_mut().find(|job| job.view.id == job_id) {
            let live = !existing.view.status().is_terminal();
            let succeeded_backfill = submission.kind == JobKind::Backfill
                && existing.view.status() == JobStatus::Succeeded;
            if live || succeeded_backfill {
                return JobStartOutcome::AlreadyExists {
                    existing_job_id: job_id.to_owned(),
                };
            }
            // Terminal id: a new run under the same identity.
            existing.run_counter += 1;
            existing.sequence = self.next_sequence.fetch_add(1, Ordering::Relaxed) + 1;
            existing.submission = submission.clone();
            let now = now_unix_secs();
            existing.view = JobView {
                dataset: submission.dataset.clone(),
                id: job_id.to_owned(),
                kind: submission.kind,
                spec: submission.spec.clone(),
                lifecycle: ProjectedJobLifecycle::Queued,
                run_id: Some(Self::run_id_for(existing.run_counter)),
                build_dir: None,
                actor: submission.actor.clone(),
                created_at_unix_secs: now,
                updated_at_unix_secs: now,
            };
        } else {
            let now = now_unix_secs();
            let sequence = self.next_sequence.fetch_add(1, Ordering::Relaxed) + 1;
            jobs.push(FakeJob {
                view: JobView {
                    dataset: submission.dataset.clone(),
                    id: job_id.to_owned(),
                    kind: submission.kind,
                    spec: submission.spec.clone(),
                    lifecycle: ProjectedJobLifecycle::Queued,
                    run_id: Some(Self::run_id_for(1)),
                    build_dir: None,
                    actor: submission.actor.clone(),
                    created_at_unix_secs: now,
                    updated_at_unix_secs: now,
                },
                submission: submission.clone(),
                sequence,
                run_counter: 1,
            });
        }
        JobStartOutcome::Started(job_id.to_owned())
    }

    /// Admits + executes one job under its deterministic id.
    fn start_job_with_id(&self, job_id: &str, submission: JobSubmission) -> JobStartOutcome {
        let outcome = self.admit_run(job_id, &submission);
        if matches!(outcome, JobStartOutcome::Started(_)) {
            self.spawn_bound_executor(job_id);
        }
        outcome
    }
}

#[async_trait]
impl JobControlPlane for InMemoryJobControlPlane {
    async fn start_job(&self, submission: JobSubmission) -> Result<JobStartOutcome, JobsError> {
        let job_id = workflow_id_for_submission(&submission);
        Ok(self.start_job_with_id(&job_id, submission))
    }

    async fn get_job(&self, id: &str) -> Result<Option<JobView>, JobsError> {
        Ok(self
            .jobs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .find(|job| job.view.id == id)
            .map(|job| job.view.clone()))
    }

    async fn list_jobs(&self, filter: JobListFilter) -> Result<Vec<JobView>, JobsError> {
        let jobs = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
        let mut matching: Vec<(u64, JobView)> = jobs
            .iter()
            .filter(|job| {
                &job.view.dataset.scope == filter.dataset_selection.scope()
                    && filter
                        .dataset_selection
                        .dataset_id()
                        .is_none_or(|dataset_id| &job.view.dataset.dataset_id == dataset_id)
                    && filter.kind.is_none_or(|kind| job.view.kind == kind)
                    && filter
                        .status
                        .is_none_or(|status| job.view.status() == status)
            })
            .map(|job| (job.sequence, job.view.clone()))
            .collect();
        matching.sort_by(|(left, _), (right, _)| right.cmp(left));
        Ok(matching.into_iter().map(|(_, view)| view).collect())
    }

    async fn cancel_job(&self, id: &str) -> Result<(), JobsError> {
        self.with_job(id, |job| {
            if !job.view.status().is_terminal() {
                job.view.lifecycle = ProjectedJobLifecycle::Cancelled {
                    attempts: job.view.attempts(),
                };
                job.view.updated_at_unix_secs = now_unix_secs();
            }
        })
        .ok_or_else(|| JobsError::JobNotFound(id.to_owned()))
    }
}

#[cfg(test)]
mod job_control_plane_tests {
    use super::*;
    use crate::execution::JobExecutionFailure;

    fn submission(kind: JobKind, dataset_id: &str) -> JobSubmission {
        JobSubmission {
            dataset: pareto_api_types::ScopedDatasetId::parse(DataScope::Public, dataset_id)
                .expect("valid scoped dataset id"),
            kind,
            spec: serde_json::json!({"sample": true}),
            actor: "tester".to_owned(),
        }
    }

    #[tokio::test]
    async fn a_second_live_singleton_of_the_same_kind_and_dataset_already_exists() {
        let control_plane = InMemoryJobControlPlane::new();
        let first = control_plane
            .start_job(submission(JobKind::Ingest, "folding"))
            .await
            .expect("first start");
        assert_eq!(first, JobStartOutcome::Started("ingest-folding".to_owned()));

        let second = control_plane
            .start_job(submission(JobKind::Ingest, "folding"))
            .await
            .expect("second start");
        assert_eq!(
            second,
            JobStartOutcome::AlreadyExists {
                existing_job_id: "ingest-folding".to_owned()
            }
        );

        // A different dataset or kind is unaffected.
        assert!(matches!(
            control_plane
                .start_job(submission(JobKind::Ingest, "stacking"))
                .await
                .expect("other dataset"),
            JobStartOutcome::Started(_)
        ));
        assert!(matches!(
            control_plane
                .start_job(submission(JobKind::Acquisition, "folding"))
                .await
                .expect("other kind"),
            JobStartOutcome::Started(_)
        ));
    }

    #[tokio::test]
    async fn a_terminal_singleton_restarts_as_a_fresh_run_of_the_same_id() {
        let control_plane = InMemoryJobControlPlane::new();
        control_plane
            .start_job(submission(JobKind::Ingest, "folding"))
            .await
            .expect("first start");
        control_plane.set_running("ingest-folding", 1);
        control_plane.fail("ingest-folding", "boom");

        let restarted = control_plane
            .start_job(submission(JobKind::Ingest, "folding"))
            .await
            .expect("restart after terminal");
        assert_eq!(
            restarted,
            JobStartOutcome::Started("ingest-folding".to_owned())
        );
        let view = control_plane
            .get_job("ingest-folding")
            .await
            .expect("get")
            .expect("present");
        assert_eq!(view.status(), JobStatus::Queued);
        assert_eq!(view.attempts(), 0);
        assert_eq!(view.error(), None);
        assert_eq!(view.run_id.as_deref(), Some("run-2"));
    }

    #[tokio::test]
    async fn a_succeeded_backfill_is_never_reexecuted_but_a_failed_one_is() {
        let control_plane = InMemoryJobControlPlane::new();
        let backfill = submission(JobKind::Backfill, "folding");
        let JobStartOutcome::Started(job_id) = control_plane
            .start_job(backfill.clone())
            .await
            .expect("first start")
        else {
            panic!("first backfill must start");
        };
        control_plane.complete(&job_id, serde_json::json!({"completion": "completed"}));

        assert_eq!(
            control_plane
                .start_job(backfill.clone())
                .await
                .expect("after success"),
            JobStartOutcome::AlreadyExists {
                existing_job_id: job_id.clone()
            }
        );

        control_plane.fail(&job_id, "later marked failed");
        assert_eq!(
            control_plane
                .start_job(backfill)
                .await
                .expect("after failure"),
            JobStartOutcome::Started(job_id)
        );
    }

    #[tokio::test]
    async fn exports_are_never_deduplicated() {
        let control_plane = InMemoryJobControlPlane::new();
        let first = control_plane
            .start_job(submission(JobKind::Export, "folding"))
            .await
            .expect("first export");
        let second = control_plane
            .start_job(submission(JobKind::Export, "folding"))
            .await
            .expect("second export");
        assert!(matches!(first, JobStartOutcome::Started(_)));
        assert!(matches!(second, JobStartOutcome::Started(_)));
        assert_ne!(first.job_id(), second.job_id());
    }

    #[tokio::test]
    async fn listing_filters_and_orders_newest_first() {
        let control_plane = InMemoryJobControlPlane::new();
        control_plane
            .start_job(submission(JobKind::Ingest, "folding"))
            .await
            .expect("ingest");
        control_plane
            .start_job(submission(JobKind::Backfill, "folding"))
            .await
            .expect("backfill");
        control_plane
            .start_job(submission(JobKind::Ingest, "stacking"))
            .await
            .expect("other dataset");
        control_plane.set_running("ingest-folding", 1);

        let all = control_plane
            .list_jobs(JobListFilter::default())
            .await
            .expect("list all");
        assert_eq!(all.len(), 3);
        assert_eq!(all[0].id, "ingest-stacking", "newest first");

        let folding_only = control_plane
            .list_jobs(JobListFilter {
                dataset_selection: crate::domain::JobDatasetSelection::One(
                    pareto_api_types::ScopedDatasetId::parse(DataScope::Public, "folding")
                        .expect("valid dataset"),
                ),
                ..JobListFilter::default()
            })
            .await
            .expect("list folding");
        assert_eq!(folding_only.len(), 2);

        let running_only = control_plane
            .list_jobs(JobListFilter {
                status: Some(JobStatus::Running),
                ..JobListFilter::default()
            })
            .await
            .expect("list running");
        assert_eq!(running_only.len(), 1);
        assert_eq!(running_only[0].id, "ingest-folding");

        let ingest_only = control_plane
            .list_jobs(JobListFilter {
                kind: Some(JobKind::Ingest),
                ..JobListFilter::default()
            })
            .await
            .expect("list ingests");
        assert_eq!(ingest_only.len(), 2);
    }

    #[tokio::test]
    async fn identical_dataset_ids_are_isolated_by_scope() {
        let control_plane = InMemoryJobControlPlane::new();
        let public_submission = submission(JobKind::Ingest, "folding");
        let organization_dataset = pareto_api_types::ScopedDatasetId::parse(
            DataScope::Organization {
                organization_id: pareto_api_types::OrganizationId::parse("org_robotics")
                    .expect("valid organization"),
            },
            "folding",
        )
        .expect("valid dataset");
        let organization_submission = JobSubmission {
            dataset: organization_dataset.clone(),
            ..public_submission.clone()
        };

        let public_job = control_plane
            .start_job(public_submission)
            .await
            .expect("start public job");
        let organization_job = control_plane
            .start_job(organization_submission)
            .await
            .expect("start organization job");
        assert_eq!(public_job.job_id(), "ingest-folding");
        assert_eq!(
            organization_job.job_id(),
            "ingest-organization/org_robotics/folding"
        );

        let public_views = control_plane
            .list_jobs(JobListFilter::default())
            .await
            .expect("list public jobs");
        assert_eq!(public_views.len(), 1);
        assert_eq!(public_views[0].dataset.scope, DataScope::Public);

        let organization_views = control_plane
            .list_jobs(JobListFilter {
                dataset_selection: crate::domain::JobDatasetSelection::One(organization_dataset),
                ..JobListFilter::default()
            })
            .await
            .expect("list organization jobs");
        assert_eq!(organization_views.len(), 1);
        assert!(matches!(
            organization_views[0].dataset.scope,
            DataScope::Organization { .. }
        ));
    }

    #[tokio::test]
    async fn cancelling_a_live_job_is_terminal_and_repeat_cancel_is_a_noop() {
        let control_plane = InMemoryJobControlPlane::new();
        control_plane
            .start_job(submission(JobKind::Ingest, "folding"))
            .await
            .expect("start");
        control_plane
            .cancel_job("ingest-folding")
            .await
            .expect("cancel live");
        let view = control_plane
            .get_job("ingest-folding")
            .await
            .expect("get")
            .expect("present");
        assert_eq!(view.status(), JobStatus::Cancelled);

        control_plane
            .cancel_job("ingest-folding")
            .await
            .expect("repeat cancel is a no-op");
        assert!(matches!(
            control_plane.cancel_job("job-unknown").await.unwrap_err(),
            JobsError::JobNotFound(_)
        ));
    }

    #[tokio::test]
    async fn a_bound_executor_drives_progress_and_the_terminal_result() {
        let control_plane = InMemoryJobControlPlane::new();
        control_plane.bind_executor(Arc::new(|request, reporter| {
            Box::pin(async move {
                reporter.record_progress(serde_json::json!({"phase": "halfway"}));
                Ok(serde_json::json!({
                    "done": true,
                    "dataset": request.dataset.dataset_id.as_str(),
                    "attempt": request.attempt_number.get(),
                }))
            })
        }));
        control_plane
            .start_job(submission(JobKind::Ingest, "folding"))
            .await
            .expect("start");

        let view = wait_for_terminal(&control_plane, "ingest-folding").await;
        assert_eq!(view.status(), JobStatus::Succeeded);
        assert_eq!(view.attempts(), 1);
        assert_eq!(
            view.progress_or_result(),
            Some(&serde_json::json!({"done": true, "dataset": "folding", "attempt": 1}))
        );
    }

    #[tokio::test]
    async fn a_business_terminal_failure_fails_on_its_first_attempt() {
        let control_plane = InMemoryJobControlPlane::new();
        control_plane.bind_executor(Arc::new(|_request, _reporter| {
            Box::pin(async move {
                Err(JobExecutionFailure::business_terminal(
                    "dataset has no episodes",
                ))
            })
        }));
        control_plane
            .start_job(submission(JobKind::Ingest, "folding"))
            .await
            .expect("start");

        let view = wait_for_terminal(&control_plane, "ingest-folding").await;
        assert_eq!(view.status(), JobStatus::Failed);
        assert_eq!(view.error(), Some("dataset has no episodes"));
        assert_eq!(
            view.attempts(),
            1,
            "business failures are never redelivered"
        );
    }

    #[tokio::test]
    async fn a_transient_failure_is_redelivered_until_it_succeeds() {
        let control_plane = InMemoryJobControlPlane::new();
        control_plane.bind_executor(Arc::new(|request, _reporter| {
            Box::pin(async move {
                if request.attempt_number.get() < 2 {
                    Err(JobExecutionFailure::transient("blip"))
                } else {
                    Ok(serde_json::json!({"recovered": true}))
                }
            })
        }));
        control_plane
            .start_job(submission(JobKind::Export, "folding"))
            .await
            .expect("start");

        let export_id = control_plane
            .list_jobs(JobListFilter::default())
            .await
            .expect("list")[0]
            .id
            .clone();
        let view = wait_for_terminal(&control_plane, &export_id).await;
        assert_eq!(view.status(), JobStatus::Succeeded);
        assert_eq!(view.attempts(), 2);
    }

    async fn wait_for_terminal(
        control_plane: &Arc<InMemoryJobControlPlane>,
        job_id: &str,
    ) -> JobView {
        for _ in 0..200 {
            if let Some(view) = control_plane.get_job(job_id).await.expect("get job")
                && view.status().is_terminal()
            {
                return view;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        panic!("job {job_id} never reached a terminal state");
    }
}
