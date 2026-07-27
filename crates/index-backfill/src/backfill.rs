//! Shared application boundary for backfilling derived index artifacts.
//!
//! CLI and durable-job callers both submit the same serializable
//! [`BackfillSpec`] and receive the same [`BackfillOutcome`]. The executor is
//! deliberately exhaustive: each artifact declares whether it needs the raw
//! dataset, and each branch opens only the index resources used by that
//! artifact.

use serde::{Deserialize, Serialize};
use pareto_lerobot::Dataset;
use pareto_storage::Storage;

use crate::error::IndexError;
use crate::opened::OpenedIndex;
use crate::preview_backfill::{
    PreviewBackfillReport, PreviewBackfillSettings, PreviewBackfillStatus,
    backfill_episode_previews, backfill_episodes_previews, backfill_previews,
};
use crate::publish::ActiveBuildSnapshot;
use crate::rrd::{
    RrdBackfillReport, RrdBackfillStatus, RrdExportSettings, backfill_episode_rrd, backfill_rrds,
};

/// Which episodes an episode-scoped artifact backfill should process.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "scope", rename_all = "snake_case", deny_unknown_fields)]
pub enum EpisodeBackfillScope {
    /// Process every episode named by the index metadata.
    All,
    /// Process one independently retryable episode. The episode must exist in
    /// the index metadata.
    Episode { episode_index: u32 },
    /// Process an INCLUSIVE range of episode indices — the fan-out grain for
    /// large datasets. A bounded number of range jobs replaces one job per
    /// episode, whose per-episode metadata commits starved Lance's manifest
    /// commit loop at fleet concurrency. Indices absent from the index
    /// metadata (quarantined or never indexed) are skipped.
    EpisodeRange {
        start_episode_index: u32,
        end_episode_index: u32,
    },
}

/// One fully-typed request to backfill a derived index artifact.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "artifact", rename_all = "snake_case", deny_unknown_fields)]
pub enum BackfillSpec {
    /// Backfill native/downscaled preview renditions.
    Previews {
        scope: EpisodeBackfillScope,
        preview_heights: Vec<u32>,
        preview_crf: u32,
    },
    /// Backfill cached Rerun recordings.
    Rrd {
        scope: EpisodeBackfillScope,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rrd_export_command_override: Option<String>,
    },
    /// Recompute the episode-ordering (clustering) sidecar. Dataset-wide by
    /// nature: the ordering ranks the whole build in one clustering pass.
    EpisodeOrdering,
}

impl EpisodeBackfillScope {
    /// Whether two scopes name at least one episode in common. `All` covers
    /// every episode, so it intersects everything — including another `All`.
    #[must_use]
    pub const fn intersects(&self, other: &Self) -> bool {
        let (own_start, own_end) = self.inclusive_bounds();
        let (other_start, other_end) = other.inclusive_bounds();
        own_start <= other_end && other_start <= own_end
    }

    /// The scope as one inclusive `[start, end]` episode-index interval.
    const fn inclusive_bounds(&self) -> (u32, u32) {
        match self {
            Self::All => (u32::MIN, u32::MAX),
            Self::Episode { episode_index } => (*episode_index, *episode_index),
            Self::EpisodeRange {
                start_episode_index,
                end_episode_index,
            } => (*start_episode_index, *end_episode_index),
        }
    }
}

impl BackfillSpec {
    /// Whether execution needs an already-opened raw dataset.
    #[must_use]
    pub const fn requires_dataset(&self) -> bool {
        matches!(self, Self::Previews { .. } | Self::Rrd { .. })
    }

    /// The episodes this artifact processes, when it is episode-scoped.
    #[must_use]
    pub const fn episode_scope(&self) -> Option<&EpisodeBackfillScope> {
        match self {
            Self::Previews { scope, .. } | Self::Rrd { scope, .. } => Some(scope),
            Self::EpisodeOrdering => None,
        }
    }

    /// Whether this artifact updates episode metadata ROWS — the one shared
    /// mutable structure in a build that a backfill writes.
    ///
    /// Only previews do. Rerun recordings land at their own deterministic
    /// per-episode key and the ordering sidecar is its own object, so neither
    /// contends for a row with anything.
    #[must_use]
    pub const fn writes_episode_metadata_rows(&self) -> bool {
        matches!(self, Self::Previews { .. })
    }

    /// Whether running these two backfills at the same time would put two
    /// writers on one episode metadata row.
    ///
    /// Episode metadata rows are written whole, so a concurrent writer's
    /// entries can be dropped by a peer that read the row before they landed —
    /// silently, and invisibly to the writer that overwrote them. Admission
    /// rejects the second submission rather than trying to repair the damage
    /// afterwards, which is not possible; see the writer concurrency contract
    /// on `flush_pending_preview_records`.
    #[must_use]
    pub fn contends_for_episode_metadata_with(&self, other: &Self) -> bool {
        if !(self.writes_episode_metadata_rows() && other.writes_episode_metadata_rows()) {
            return false;
        }
        match (self.episode_scope(), other.episode_scope()) {
            (Some(own_scope), Some(other_scope)) => own_scope.intersects(other_scope),
            // Unreachable while previews are the only metadata-row writer and
            // are episode-scoped; a future row-writing artifact without a
            // scope must be treated as covering everything.
            _ => true,
        }
    }
}

/// Aggregate result of a preview-rendition backfill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreviewBackfillOutcome {
    pub episodes: u64,
    pub episodes_updated: u64,
    pub renditions_created: u64,
    pub renditions_recorded: u64,
}

impl From<PreviewBackfillReport> for PreviewBackfillOutcome {
    fn from(report: PreviewBackfillReport) -> Self {
        Self {
            episodes: report.episodes,
            episodes_updated: report.episodes_updated,
            renditions_created: report.renditions_created,
            renditions_recorded: report.renditions_recorded,
        }
    }
}

impl From<PreviewBackfillStatus> for PreviewBackfillOutcome {
    fn from(status: PreviewBackfillStatus) -> Self {
        match status {
            PreviewBackfillStatus::AlreadyComplete { .. } => Self {
                episodes: 1,
                episodes_updated: 0,
                renditions_created: 0,
                renditions_recorded: 0,
            },
            PreviewBackfillStatus::Written {
                renditions_created,
                renditions_recorded,
                ..
            } => Self {
                episodes: 1,
                episodes_updated: 1,
                renditions_created,
                renditions_recorded,
            },
        }
    }
}

/// Aggregate result of an episode-ordering recompute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EpisodeOrderingBackfillOutcome {
    /// Episodes ranked into the rewritten sidecar.
    pub episodes_ranked: u64,
}

/// Aggregate result of a Rerun-recording backfill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RrdBackfillOutcome {
    pub episodes: u64,
    pub recordings_written: u64,
}

impl From<RrdBackfillReport> for RrdBackfillOutcome {
    fn from(report: RrdBackfillReport) -> Self {
        Self {
            episodes: report.episodes,
            recordings_written: report.recordings_written,
        }
    }
}

impl From<RrdBackfillStatus> for RrdBackfillOutcome {
    fn from(status: RrdBackfillStatus) -> Self {
        let recordings_written = match status {
            RrdBackfillStatus::AlreadyPresent { .. } => 0,
            RrdBackfillStatus::Written { .. } => 1,
        };
        Self {
            episodes: 1,
            recordings_written,
        }
    }
}

/// Serializable outcome shared by direct and durable backfill execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "artifact",
    content = "outcome",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum BackfillOutcome {
    Previews(PreviewBackfillOutcome),
    Rrd(RrdBackfillOutcome),
    EpisodeOrdering(EpisodeOrderingBackfillOutcome),
}

/// Executes one backfill against exactly the active build captured by
/// `active_snapshot`.
///
/// The caller owns active-build freshness policy. This function never rereads
/// `active.json`, which keeps durable redelivery pinned to the build named by
/// its job.
///
/// # Errors
///
/// Returns [`IndexError::InvalidConfig`] when a dataset-requiring spec is
/// executed without a dataset or preview settings are invalid. Artifact,
/// storage, dataset, and Lance failures retain their existing typed variants.
pub async fn execute_backfill(
    index_root: &Storage,
    active_snapshot: &ActiveBuildSnapshot,
    dataset: Option<&Dataset>,
    spec: &BackfillSpec,
) -> Result<BackfillOutcome, IndexError> {
    match spec {
        BackfillSpec::Previews {
            scope,
            preview_heights,
            preview_crf,
        } => {
            let dataset = require_dataset(dataset, "previews")?;
            let settings = PreviewBackfillSettings::new(preview_heights.clone(), *preview_crf)?;
            let index = open_pinned_index(index_root, active_snapshot).await?;
            let outcome = match scope {
                EpisodeBackfillScope::All => {
                    backfill_previews(&index, dataset, &settings).await?.into()
                }
                EpisodeBackfillScope::Episode { episode_index } => {
                    backfill_episode_previews(&index, dataset, *episode_index, &settings)
                        .await?
                        .into()
                }
                EpisodeBackfillScope::EpisodeRange {
                    start_episode_index,
                    end_episode_index,
                } => {
                    let episode_indices = indexed_episode_indices_in_range(
                        &index,
                        *start_episode_index,
                        *end_episode_index,
                    )?;
                    backfill_episodes_previews(&index, dataset, &episode_indices, &settings)
                        .await?
                        .into()
                }
            };
            Ok(BackfillOutcome::Previews(outcome))
        }
        BackfillSpec::Rrd {
            scope,
            rrd_export_command_override,
        } => {
            let dataset = require_dataset(dataset, "rrd")?;
            let settings =
                RrdExportSettings::from_command_override(rrd_export_command_override.as_deref());
            let index = open_pinned_index(index_root, active_snapshot).await?;
            let outcome = match scope {
                EpisodeBackfillScope::All => {
                    backfill_rrds(&index, dataset, &settings).await?.into()
                }
                EpisodeBackfillScope::Episode { episode_index } => {
                    backfill_episode_rrd(&index, dataset, *episode_index, &settings)
                        .await?
                        .into()
                }
                EpisodeBackfillScope::EpisodeRange {
                    start_episode_index,
                    end_episode_index,
                } => {
                    let episode_indices = indexed_episode_indices_in_range(
                        &index,
                        *start_episode_index,
                        *end_episode_index,
                    )?;
                    let mut range_outcome = RrdBackfillOutcome {
                        episodes: 0,
                        recordings_written: 0,
                    };
                    for episode_index in episode_indices {
                        let status =
                            backfill_episode_rrd(&index, dataset, episode_index, &settings).await?;
                        range_outcome.episodes += 1;
                        if matches!(status, RrdBackfillStatus::Written { .. }) {
                            range_outcome.recordings_written += 1;
                        }
                    }
                    range_outcome
                }
            };
            Ok(BackfillOutcome::Rrd(outcome))
        }
        BackfillSpec::EpisodeOrdering => {
            let index = open_pinned_index(index_root, active_snapshot).await?;
            let ordering_status = crate::ordering::build_episode_ordering(&index).await?;
            let episodes_ranked = match ordering_status {
                crate::ordering::OrderingStatus::Written { episodes } => u64::from(episodes),
                crate::ordering::OrderingStatus::WrittenEmpty => 0,
            };
            Ok(BackfillOutcome::EpisodeOrdering(
                EpisodeOrderingBackfillOutcome { episodes_ranked },
            ))
        }
    }
}

async fn open_pinned_index(
    index_root: &Storage,
    active_snapshot: &ActiveBuildSnapshot,
) -> Result<OpenedIndex, IndexError> {
    OpenedIndex::open(active_snapshot.build_storage(index_root)?).await
}

fn require_dataset<'dataset>(
    dataset: Option<&'dataset Dataset>,
    artifact_name: &str,
) -> Result<&'dataset Dataset, IndexError> {
    dataset.ok_or_else(|| IndexError::InvalidConfig {
        detail: format!("the {artifact_name} backfill requires a raw dataset"),
    })
}

/// Resolves an inclusive episode-index range against the index metadata,
/// keeping only episodes that are actually indexed. Intersecting FIRST bounds
/// the work by the index size, so an oversized range is harmless rather than
/// an allocation hazard.
fn indexed_episode_indices_in_range(
    index: &OpenedIndex,
    start_episode_index: u32,
    end_episode_index: u32,
) -> Result<Vec<u32>, IndexError> {
    if start_episode_index > end_episode_index {
        return Err(IndexError::InvalidConfig {
            detail: format!(
                "episode range start {start_episode_index} exceeds end {end_episode_index}"
            ),
        });
    }
    let indexed_episode_indices =
        index
            .indexed_episode_indices()
            .ok_or_else(|| IndexError::ArtifactBackfill {
                detail: "cannot backfill an episode range: the index has no episode metadata"
                    .to_owned(),
            })?;
    Ok(indexed_episode_indices
        .into_iter()
        .filter(|episode_index| (start_episode_index..=end_episode_index).contains(episode_index))
        .collect())
}

#[cfg(test)]
mod episode_metadata_contention_tests {
    use super::*;

    fn previews(scope: EpisodeBackfillScope) -> BackfillSpec {
        BackfillSpec::Previews {
            scope,
            preview_heights: vec![480],
            preview_crf: 20,
        }
    }

    fn rrd(scope: EpisodeBackfillScope) -> BackfillSpec {
        BackfillSpec::Rrd {
            scope,
            rrd_export_command_override: None,
        }
    }

    const fn range(start_episode_index: u32, end_episode_index: u32) -> EpisodeBackfillScope {
        EpisodeBackfillScope::EpisodeRange {
            start_episode_index,
            end_episode_index,
        }
    }

    #[test]
    fn shards_that_partition_a_dataset_never_contend() {
        // The fan-out grain for a large dataset: adjacent INCLUSIVE ranges.
        // Rejecting these would break sharded previews backfills outright.
        assert!(
            !previews(range(0, 16_122))
                .contends_for_episode_metadata_with(&previews(range(16_123, 32_245)))
        );
    }

    #[test]
    fn overlapping_previews_ranges_contend_in_both_directions() {
        let earlier = previews(range(0, 100));
        let overlapping = previews(range(100, 200));
        assert!(earlier.contends_for_episode_metadata_with(&overlapping));
        assert!(overlapping.contends_for_episode_metadata_with(&earlier));
    }

    #[test]
    fn a_dataset_wide_previews_backfill_contends_with_every_other_one() {
        let dataset_wide = previews(EpisodeBackfillScope::All);
        assert!(dataset_wide.contends_for_episode_metadata_with(&previews(range(7, 9))));
        assert!(dataset_wide.contends_for_episode_metadata_with(&previews(
            EpisodeBackfillScope::Episode { episode_index: 3 }
        )));
        assert!(
            dataset_wide.contends_for_episode_metadata_with(&previews(EpisodeBackfillScope::All))
        );
    }

    #[test]
    fn single_episode_scopes_contend_only_with_their_own_episode() {
        let one = previews(EpisodeBackfillScope::Episode { episode_index: 5 });
        assert!(one.contends_for_episode_metadata_with(&previews(range(4, 6))));
        assert!(!one.contends_for_episode_metadata_with(&previews(range(6, 9))));
        assert!(!one.contends_for_episode_metadata_with(&previews(
            EpisodeBackfillScope::Episode { episode_index: 6 }
        )));
    }

    /// Rerun recordings land at their own per-episode key and the ordering
    /// sidecar is its own object: neither writes a metadata ROW, so neither may
    /// be blocked by (or block) a previews backfill.
    #[test]
    fn artifacts_that_do_not_write_metadata_rows_never_contend() {
        let overlapping_scope = EpisodeBackfillScope::All;
        assert!(!rrd(overlapping_scope.clone()).writes_episode_metadata_rows());
        assert!(!BackfillSpec::EpisodeOrdering.writes_episode_metadata_rows());

        assert!(
            !rrd(overlapping_scope.clone())
                .contends_for_episode_metadata_with(&previews(overlapping_scope.clone()))
        );
        assert!(
            !previews(overlapping_scope.clone())
                .contends_for_episode_metadata_with(&rrd(overlapping_scope.clone()))
        );
        assert!(
            !rrd(overlapping_scope.clone())
                .contends_for_episode_metadata_with(&rrd(overlapping_scope.clone()))
        );
        assert!(
            !BackfillSpec::EpisodeOrdering
                .contends_for_episode_metadata_with(&previews(overlapping_scope))
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backfill_specs_round_trip_through_json() {
        let specs = [
            BackfillSpec::Previews {
                scope: EpisodeBackfillScope::All,
                preview_heights: vec![360, 720],
                preview_crf: 20,
            },
            BackfillSpec::Previews {
                scope: EpisodeBackfillScope::Episode { episode_index: 42 },
                preview_heights: vec![480],
                preview_crf: 23,
            },
            BackfillSpec::Previews {
                scope: EpisodeBackfillScope::EpisodeRange {
                    start_episode_index: 250,
                    end_episode_index: 499,
                },
                preview_heights: vec![720],
                preview_crf: 20,
            },
            BackfillSpec::Rrd {
                scope: EpisodeBackfillScope::All,
                rrd_export_command_override: None,
            },
            BackfillSpec::Rrd {
                scope: EpisodeBackfillScope::Episode { episode_index: 7 },
                rrd_export_command_override: Some("uv run rrd-export".to_owned()),
            },
        ];

        for spec in specs {
            let serialized = serde_json::to_vec(&spec).expect("serialize backfill spec");
            let deserialized =
                serde_json::from_slice(&serialized).expect("deserialize backfill spec");
            assert_eq!(spec, deserialized);
        }
    }

    #[test]
    fn backfill_spec_rejects_unknown_artifacts_and_fields() {
        let unknown_artifact =
            serde_json::from_str::<BackfillSpec>(r#"{"artifact":"episode_embeddings"}"#);
        assert!(unknown_artifact.is_err());

        let unknown_artifact_field = serde_json::from_str::<BackfillSpec>(
            r#"{
                "artifact":"previews",
                "scope":{"scope":"all"},
                "preview_heights":[360],
                "preview_crf":20,
                "unexpected":true
            }"#,
        );
        assert!(unknown_artifact_field.is_err());

        let unknown_scope_field = serde_json::from_str::<BackfillSpec>(
            r#"{
                "artifact":"previews",
                "scope":{"scope":"episode","episode_index":3,"unexpected":true},
                "preview_heights":[360],
                "preview_crf":20
            }"#,
        );
        assert!(unknown_scope_field.is_err());
    }

    #[test]
    fn backfill_outcomes_round_trip_through_json() {
        let outcomes = [
            BackfillOutcome::Previews(PreviewBackfillOutcome {
                episodes: 12,
                episodes_updated: 3,
                renditions_created: 5,
                renditions_recorded: 6,
            }),
            BackfillOutcome::Rrd(RrdBackfillOutcome {
                episodes: 12,
                recordings_written: 4,
            }),
        ];

        for outcome in outcomes {
            let serialized = serde_json::to_vec(&outcome).expect("serialize backfill outcome");
            let deserialized =
                serde_json::from_slice(&serialized).expect("deserialize backfill outcome");
            assert_eq!(outcome, deserialized);
        }
    }
}
