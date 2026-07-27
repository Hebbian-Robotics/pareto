//! Durable backfill job parameters and completion records.
//!
//! The artifact operation itself belongs to `pareto-index`, where direct CLI
//! execution and worker execution share one exhaustive dispatcher. This module
//! adds only the control-plane facts a durable server job needs: why it was
//! created, which published build it is fenced to, and where the registered raw
//! dataset lives.

use serde::{Deserialize, Serialize};
use pareto_index::{ActiveBuildSnapshot, BackfillOutcome, BackfillSpec};
use pareto_jobs::{JobId, JobKind, JobSubmission};

/// Why a durable backfill row exists. Ingest children include their parent id
/// so a redelivered ingest can distinguish its outbox rows from an identical
/// manually requested backfill.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
pub enum BackfillOrigin {
    Manual,
    Ingest { source_ingest_job_id: JobId },
}

/// The exact index publication a job is allowed to mutate.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "layout", rename_all = "snake_case", deny_unknown_fields)]
pub enum BackfillIndexTarget {
    /// Transactionally published indexes live in a captured build directory.
    PublishedBuild { build_dir: String },
}

impl BackfillIndexTarget {
    pub fn from_active_snapshot(active_snapshot: &ActiveBuildSnapshot) -> Option<Self> {
        active_snapshot
            .pointer
            .as_ref()
            .map(|pointer| Self::PublishedBuild {
                build_dir: pointer.build_dir.clone(),
            })
    }

    pub fn matches_active_snapshot(&self, active_snapshot: &ActiveBuildSnapshot) -> bool {
        active_snapshot.pointer.as_ref().is_some_and(|pointer| {
            let Self::PublishedBuild { build_dir } = self;
            pointer.build_dir == *build_dir
        })
    }
}

/// Fully resolved parameters stored in one generic `JobKind::Backfill` row.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BackfillJobSpec {
    pub origin: BackfillOrigin,
    pub dataset_root: String,
    pub target: BackfillIndexTarget,
    pub operation: BackfillSpec,
    /// Operator-chosen identity label, serialized into this spec — and
    /// therefore into the canonical hash behind the deterministic
    /// `backfill-{dataset}-{hash}` job id — but never read by execution. This
    /// is the sanctioned identity-buster: backfill workflow ids reuse with
    /// `AllowDuplicateFailedOnly`, so an operation whose identical spec
    /// already SUCCEEDED on the same build (e.g. previews, re-run for
    /// native-rung recompaction) is silently adopted unless a fresh label
    /// gives the resubmission a fresh id. Skipped when absent so label-free
    /// submissions keep their historical ids.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_label: Option<String>,
}

impl BackfillJobSpec {
    /// Converts this resolved backfill specification into a job submission.
    ///
    /// # Errors
    ///
    /// Returns [`serde_json::Error`] when the specification cannot be serialized.
    pub fn to_submission(
        &self,
        dataset: &pareto_api_types::ScopedDatasetId,
        actor: &str,
    ) -> Result<JobSubmission, serde_json::Error> {
        Ok(JobSubmission {
            dataset: dataset.clone(),
            kind: JobKind::Backfill,
            spec: serde_json::to_value(self)?,
            actor: actor.to_owned(),
        })
    }
}

/// Durable result committed atomically with a backfill row's terminal status.
/// The recovery branch also understands a completion left on a running row by
/// the pre-cutover two-step writer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "completion", rename_all = "snake_case", deny_unknown_fields)]
pub enum BackfillCompletion {
    Completed {
        result: BackfillOutcome,
    },
    Superseded {
        operation: BackfillSpec,
        target: BackfillIndexTarget,
    },
}

#[cfg(test)]
mod run_label_identity_tests {
    use super::*;
    use pareto_index::{BackfillSpec, EpisodeBackfillScope};
    use pareto_jobs::workflow_id_for_submission;

    fn previews_job_spec(run_label: Option<String>) -> BackfillJobSpec {
        BackfillJobSpec {
            origin: BackfillOrigin::Manual,
            dataset_root: "gs://bucket/datasets/example".to_owned(),
            target: BackfillIndexTarget::PublishedBuild {
                build_dir: "builds/example".to_owned(),
            },
            operation: BackfillSpec::Previews {
                scope: EpisodeBackfillScope::All,
                preview_heights: vec![480, 720, 1080],
                preview_crf: 20,
            },
            run_label,
        }
    }

    /// The run label exists ONLY to vary the deterministic job id: a fresh
    /// label must yield a fresh id, while an absent label must serialize to
    /// the exact pre-label wire shape so historical submissions keep their
    /// ids (the hash covers the canonical JSON).
    #[test]
    fn a_run_label_varies_the_job_id_and_an_absent_one_keeps_the_legacy_wire_shape() {
        let dataset = pareto_api_types::ScopedDatasetId::parse(
            pareto_api_types::DataScope::Public,
            "example",
        )
        .expect("valid scoped dataset id");
        let unlabeled = previews_job_spec(None)
            .to_submission(&dataset, "test")
            .expect("serializable spec");
        let relabeled = previews_job_spec(Some("recompaction-2026-07".to_owned()))
            .to_submission(&dataset, "test")
            .expect("serializable spec");

        assert!(
            unlabeled.spec.get("run_label").is_none(),
            "an absent label must not appear on the wire"
        );
        assert_ne!(
            workflow_id_for_submission(&unlabeled),
            workflow_id_for_submission(&relabeled)
        );
    }
}

#[cfg(test)]
mod worker_class_routing_tests {
    use super::*;
    use pareto_index::PreviewBackfillSettings;
    use pareto_jobs::{WorkerClass, worker_class_for_submission};

    /// Guards the cross-crate contract behind backfill routing:
    /// `pareto_jobs::worker_class_for_job` peeks at the serialized
    /// `BackfillJobSpec` by field name, so every canonical elaboration must
    /// keep routing to the intended worker class — preview transcodes to the
    /// media-GPU queue, everything else to the CPU queue.
    #[test]
    fn every_canonical_elaboration_routes_to_its_worker_class() {
        let preview_settings =
            PreviewBackfillSettings::new(vec![480], 20).expect("valid preview settings");
        for elaboration in pareto_index::CANONICAL_ELABORATIONS {
            let job_spec = BackfillJobSpec {
                origin: BackfillOrigin::Manual,
                dataset_root: "gs://bucket/datasets/example".to_owned(),
                target: BackfillIndexTarget::PublishedBuild {
                    build_dir: "builds/example".to_owned(),
                },
                operation: pareto_index::dataset_wide_backfill_spec(
                    elaboration.kind,
                    &preview_settings,
                    None,
                ),
                run_label: None,
            };
            let dataset = pareto_api_types::ScopedDatasetId::parse(
                pareto_api_types::DataScope::Public,
                "example",
            )
            .expect("valid scoped dataset id");
            let submission = job_spec
                .to_submission(&dataset, "test")
                .expect("serializable spec");
            let expected_class = match elaboration.kind {
                pareto_index::ElaborationKind::Previews => WorkerClass::GpuMedia,
                pareto_index::ElaborationKind::Rrd => WorkerClass::Cpu,
            };
            assert_eq!(
                worker_class_for_submission(&submission),
                expected_class,
                "{:?} routes to the wrong worker class",
                elaboration.kind
            );
        }
    }
}
