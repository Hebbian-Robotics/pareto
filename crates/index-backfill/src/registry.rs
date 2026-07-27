//! The single canonical registry of post-ingest elaborations.
//!
//! An *elaboration* is a derived index artifact materialized after (or during)
//! a build: preview renditions, the ANN vector index, the representativeness
//! ordering, and so on. This module is the ONE ordered enumeration of every
//! elaboration that exists. Both consumers — the durable worker's post-ingest
//! fan-out and the CLI's `backfill all` — walk [`CANONICAL_ELABORATIONS`]
//! instead of hand-listing artifacts, and both dispatch on [`ElaborationKind`]
//! through an exhaustive `match`. Adding a variant is therefore a compile error
//! until every consumer handles it: no elaboration can be silently skipped.
//!
//! # Ordering and parallelism
//!
//! Each entry carries an ascending [`CanonicalElaboration::priority`] and an
//! [`ElaborationConcurrency`] flag. Priority is a total order used to sequence
//! job creation (worker) and staged execution (CLI). The concurrency flag
//! records whether an elaboration has a shared mutable target.
//!
//! Every current elaboration writes a target no OTHER kind writes: previews own
//! the episode metadata rows, Rerun recordings their own per-episode keys, the
//! ordering its own sidecar. So all of them are
//! [`ElaborationConcurrency::Parallel`] and may run alongside their stage peers.
//!
//! That says nothing about two backfills of the SAME kind. Episode metadata
//! rows are written whole, so two live previews backfills over overlapping
//! episodes would silently drop each other's renditions; admission rejects the
//! second one — see `BackfillSpec::contends_for_episode_metadata_with`.

use crate::backfill::{BackfillSpec, EpisodeBackfillScope};
use crate::preview_backfill::PreviewBackfillSettings;
use pareto_api_types::{BackfillRequest, EpisodeIndexRange};
use pareto_index_core::IndexError;

/// Identity of one canonical post-ingest elaboration. Every derived index
/// artifact appears here exactly once.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ElaborationKind {
    /// Downscaled preview video renditions (user-visible thumbnails first).
    Previews,
    /// Per-episode Rerun recording sidecars (heavy, environment-gated).
    Rrd,
}

impl ElaborationKind {
    /// Canonical snake-case name used by logs and machine output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Previews => "previews",
            Self::Rrd => "rrd",
        }
    }
}

/// Whether an elaboration is a single dataset-wide unit of work or fans out to
/// one independently retryable unit per episode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElaborationScope {
    /// One unit of work covering every episode in a single execution.
    DatasetWide,
    /// One independently retryable unit of work per episode. The durable worker
    /// fans these out per episode; direct execution runs them whole.
    PerEpisode,
}

/// Whether an elaboration may execute concurrently with its stage peers in an
/// inline runner, or must hold its execution slot alone.
///
/// This governs the CLI's inline `backfill all` runner, where distinct
/// elaborations would otherwise run in one process. It does NOT constrain the
/// durable worker's per-episode fan-out: those jobs are bounded by the job
/// control plane's execution permits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElaborationConcurrency {
    /// May run concurrently with adjacent parallel-safe elaborations.
    Parallel,
    /// Must run alone because it owns a shared mutable target.
    Serialized,
}

/// One entry of the canonical registry.
#[derive(Debug, Clone, Copy)]
pub struct CanonicalElaboration {
    /// The elaboration this entry describes.
    pub kind: ElaborationKind,
    /// Ascending execution priority. Lower values are created and executed
    /// first; the values are distinct, giving a total order.
    pub priority: u16,
    /// Whether the durable worker fans this elaboration out per episode.
    pub scope: ElaborationScope,
    /// Whether an inline runner may co-execute this elaboration with peers.
    pub concurrency: ElaborationConcurrency,
    /// Mirrors [`BackfillSpec::requires_dataset`] so a planner can reason about
    /// the raw-dataset requirement before constructing a concrete spec. Kept
    /// consistent with the spec by
    /// [`tests::registry_dataset_requirement_matches_spec`].
    pub requires_dataset: bool,
}

/// The full ordered set of post-ingest elaborations — the single source of
/// truth for what elaborations exist and in what order. Entries are listed in
/// ascending [`CanonicalElaboration::priority`].
pub const CANONICAL_ELABORATIONS: &[CanonicalElaboration] = &[
    // User-visible thumbnails first.
    CanonicalElaboration {
        kind: ElaborationKind::Previews,
        priority: 10,
        scope: ElaborationScope::PerEpisode,
        concurrency: ElaborationConcurrency::Parallel,
        requires_dataset: true,
    },
    // Heaviest and environment-gated: recordings come last.
    CanonicalElaboration {
        kind: ElaborationKind::Rrd,
        priority: 70,
        scope: ElaborationScope::PerEpisode,
        concurrency: ElaborationConcurrency::Parallel,
        requires_dataset: true,
    },
];

/// Builds the dataset-wide [`BackfillSpec`] for `kind` — every episode handled
/// in a single execution. Per-episode fan-out for previews and recordings is
/// the durable worker's concern; direct execution (the CLI) runs each
/// elaboration whole with [`EpisodeBackfillScope::All`].
///
/// `preview_settings` supplies the preview ladder/quality; `rrd_command_override`
/// supplies the executing host's Rerun exporter command. Both are ignored by
/// the kinds that do not consume them.
#[must_use]
pub fn dataset_wide_backfill_spec(
    kind: ElaborationKind,
    preview_settings: &PreviewBackfillSettings,
    rrd_command_override: Option<String>,
) -> BackfillSpec {
    match kind {
        ElaborationKind::Previews => BackfillSpec::Previews {
            scope: EpisodeBackfillScope::All,
            preview_heights: preview_settings.preview_heights().to_vec(),
            preview_crf: preview_settings.preview_crf(),
        },
        ElaborationKind::Rrd => BackfillSpec::Rrd {
            scope: EpisodeBackfillScope::All,
            rrd_export_command_override: rrd_command_override,
        },
    }
}

/// Parses a transport request into the canonical executable operation.
///
/// # Errors
///
/// Returns [`IndexError`] when preview settings violate the shared index
/// contract.
pub fn backfill_spec_from_request(
    request: BackfillRequest,
    rrd_command_override: Option<String>,
) -> Result<BackfillSpec, IndexError> {
    Ok(match request {
        BackfillRequest::Previews {
            preview_heights,
            preview_crf,
            episode_index,
            episode_range,
        } => {
            let default_settings = PreviewBackfillSettings::default();
            let settings = PreviewBackfillSettings::new(
                preview_heights.unwrap_or_else(|| default_settings.preview_heights().to_vec()),
                preview_crf.unwrap_or_else(|| default_settings.preview_crf()),
            )?;
            BackfillSpec::Previews {
                scope: episode_backfill_scope(episode_index, episode_range)?,
                preview_heights: settings.preview_heights().to_vec(),
                preview_crf: settings.preview_crf(),
            }
        }
        BackfillRequest::Rrd => BackfillSpec::Rrd {
            scope: EpisodeBackfillScope::All,
            rrd_export_command_override: rrd_command_override,
        },
        BackfillRequest::EpisodeOrdering => BackfillSpec::EpisodeOrdering,
    })
}

/// Parses the two optional request-level scope fields into the one canonical
/// scope, rejecting contradictory or reversed inputs at the boundary.
fn episode_backfill_scope(
    episode_index: Option<u32>,
    episode_range: Option<EpisodeIndexRange>,
) -> Result<EpisodeBackfillScope, IndexError> {
    match (episode_index, episode_range) {
        (Some(_), Some(_)) => Err(IndexError::InvalidConfig {
            detail: "episode_index and episode_range are mutually exclusive".to_owned(),
        }),
        (Some(episode_index), None) => Ok(EpisodeBackfillScope::Episode { episode_index }),
        (None, Some(range)) => {
            if range.start_episode_index > range.end_episode_index {
                return Err(IndexError::InvalidConfig {
                    detail: format!(
                        "episode_range start {} exceeds end {}",
                        range.start_episode_index, range.end_episode_index
                    ),
                });
            }
            Ok(EpisodeBackfillScope::EpisodeRange {
                start_episode_index: range.start_episode_index,
                end_episode_index: range.end_episode_index,
            })
        }
        (None, None) => Ok(EpisodeBackfillScope::All),
    }
}

/// Builds the API request for one registry elaboration.
#[must_use]
pub fn backfill_request_for_elaboration(
    kind: ElaborationKind,
    preview_settings: &PreviewBackfillSettings,
) -> BackfillRequest {
    match kind {
        ElaborationKind::Previews => BackfillRequest::Previews {
            preview_heights: Some(preview_settings.preview_heights().to_vec()),
            preview_crf: Some(preview_settings.preview_crf()),
            episode_index: None,
            episode_range: None,
        },
        ElaborationKind::Rrd => BackfillRequest::Rrd,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn priorities_are_strictly_ascending_and_distinct() {
        let priorities: Vec<u16> = CANONICAL_ELABORATIONS
            .iter()
            .map(|elaboration| elaboration.priority)
            .collect();
        let mut sorted = priorities.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(
            priorities, sorted,
            "registry entries must be listed in strictly ascending priority order"
        );
    }

    #[test]
    fn every_kind_appears_exactly_once() {
        let kinds = [ElaborationKind::Previews, ElaborationKind::Rrd];
        for kind in kinds {
            let occurrences = CANONICAL_ELABORATIONS
                .iter()
                .filter(|elaboration| elaboration.kind == kind)
                .count();
            assert_eq!(occurrences, 1, "{kind:?} must appear exactly once");
        }
        assert_eq!(CANONICAL_ELABORATIONS.len(), kinds.len());
    }

    #[test]
    fn registry_dataset_requirement_matches_spec() {
        let preview_settings =
            PreviewBackfillSettings::new(vec![480], 20).expect("valid preview settings");
        for elaboration in CANONICAL_ELABORATIONS {
            let spec = dataset_wide_backfill_spec(elaboration.kind, &preview_settings, None);
            assert_eq!(
                spec.requires_dataset(),
                elaboration.requires_dataset,
                "{:?} declares the wrong dataset requirement",
                elaboration.kind
            );
        }
    }

    #[test]
    fn previews_request_with_an_episode_index_scopes_the_spec_to_that_episode() {
        let spec = backfill_spec_from_request(
            BackfillRequest::Previews {
                preview_heights: None,
                preview_crf: None,
                episode_index: Some(7),
                episode_range: None,
            },
            None,
        )
        .expect("default preview settings are valid");
        let BackfillSpec::Previews { scope, .. } = spec else {
            panic!("expected a previews spec");
        };
        assert_eq!(scope, EpisodeBackfillScope::Episode { episode_index: 7 });
    }

    #[test]
    fn previews_request_with_an_episode_range_scopes_the_spec_to_that_range() {
        let spec = backfill_spec_from_request(
            BackfillRequest::Previews {
                preview_heights: None,
                preview_crf: None,
                episode_index: None,
                episode_range: Some(EpisodeIndexRange {
                    start_episode_index: 250,
                    end_episode_index: 499,
                }),
            },
            None,
        )
        .expect("default preview settings are valid");
        let BackfillSpec::Previews { scope, .. } = spec else {
            panic!("expected a previews spec");
        };
        assert_eq!(
            scope,
            EpisodeBackfillScope::EpisodeRange {
                start_episode_index: 250,
                end_episode_index: 499,
            }
        );
    }

    #[test]
    fn previews_request_rejects_contradictory_and_reversed_scopes() {
        let both_scopes = backfill_spec_from_request(
            BackfillRequest::Previews {
                preview_heights: None,
                preview_crf: None,
                episode_index: Some(7),
                episode_range: Some(EpisodeIndexRange {
                    start_episode_index: 0,
                    end_episode_index: 9,
                }),
            },
            None,
        );
        assert!(both_scopes.is_err());

        let reversed_range = backfill_spec_from_request(
            BackfillRequest::Previews {
                preview_heights: None,
                preview_crf: None,
                episode_index: None,
                episode_range: Some(EpisodeIndexRange {
                    start_episode_index: 9,
                    end_episode_index: 0,
                }),
            },
            None,
        );
        assert!(reversed_range.is_err());
    }

    #[test]
    fn previews_request_without_an_episode_scope_covers_the_whole_dataset() {
        let spec = backfill_spec_from_request(
            BackfillRequest::Previews {
                preview_heights: None,
                preview_crf: None,
                episode_index: None,
                episode_range: None,
            },
            None,
        )
        .expect("default preview settings are valid");
        let BackfillSpec::Previews { scope, .. } = spec else {
            panic!("expected a previews spec");
        };
        assert_eq!(scope, EpisodeBackfillScope::All);

        // The registry's own elaboration requests stay dataset-wide too.
        let preview_settings =
            PreviewBackfillSettings::new(vec![480], 20).expect("valid preview settings");
        assert_eq!(
            backfill_request_for_elaboration(ElaborationKind::Previews, &preview_settings),
            BackfillRequest::Previews {
                preview_heights: Some(vec![480]),
                preview_crf: Some(20),
                episode_index: None,
                episode_range: None,
            }
        );
    }

    #[test]
    fn current_elaborations_have_disjoint_or_row_conditional_targets() {
        for elaboration in CANONICAL_ELABORATIONS {
            assert_eq!(
                elaboration.concurrency,
                ElaborationConcurrency::Parallel,
                "{:?} unexpectedly owns a process-wide mutable target",
                elaboration.kind
            );
        }
    }
}
