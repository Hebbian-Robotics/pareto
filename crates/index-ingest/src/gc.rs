//! Operator-run garbage collection of dead build directories.
//!
//! Failed and superseded builds leave whole directories under an index root's
//! `builds/` prefix. Nothing in the pipeline ever deletes them — resubmission
//! converges on the content-addressed build directory instead — so pruning is
//! an explicit operator action: plan first (the default), then re-run with
//! apply.
//!
//! The plan keeps a directory when ANY of these hold, and deletes it
//! otherwise:
//!
//! - it is the `active.json` target (the published index);
//! - a chunk marker of the ACTIVE build references it (markers name their
//!   winning attempt build-dir-relative by contract, so this only matches a
//!   marker that escapes to an index-root-relative `builds/...` prefix — a
//!   rescue/synthesized marker adopting another directory's table). The
//!   invariant: never GC a directory referenced by live chunk markers;
//! - its newest observed write is younger than the age floor, or its age
//!   cannot be observed at all. A ZERO age floor disables this guard
//!   entirely, including for unknown-age directories.
//!
//! # What the age floor can and cannot prove
//!
//! A FRESH in-flight build keeps writing probe-visible objects (plan.json,
//! then chunk markers), so the floor protects it. A RESUMED build does NOT:
//! plan and markers are create-if-absent (a resume refreshes nothing at those
//! keys) and its live writes land under data subtrees the probe never lists.
//! Storage listings therefore cannot prove liveness for a resumed run — that
//! is why this GC is operator-run and dry-run by default, why unsealed
//! condemned directories are called out (`GcDirectory::sealed`), and why the
//! operator must confirm no resubmitted job is in flight before applying.
//!
//! Everything the plan reads is bounded: one delimiter listing of `builds/`,
//! and per candidate two exact-prefix delimiter listings (its top-level
//! objects and its chunk markers). The data subtrees — `chunks/`, `assets/`,
//! `*.lance/` — are never listed except by the deletion itself.

use std::collections::BTreeSet;
use std::time::{Duration, SystemTime};

use pareto_storage::Storage;

use crate::error::IndexError;
use crate::finalize::ChunkMarker;
use crate::publish::read_active_pointer;

const BUILDS_PREFIX: &str = "builds";

/// One `builds/` child directory with its observed age, as input to
/// [`plan_index_gc`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GcCandidate {
    /// Directory name directly under `builds/`.
    pub dir_name: String,
    /// Newest observed write among the directory's top-level objects and
    /// chunk markers; `None` when neither exists (an empty or data-only
    /// prefix).
    pub newest_write: Option<SystemTime>,
    /// Whether the directory holds a completeness manifest. An unsealed
    /// directory MAY be a resumed in-flight build the age probe cannot see —
    /// surfaced so the operator confirms before applying.
    pub sealed: bool,
}

/// What the plan decided for one build directory, with the reason encoded so
/// the operator (and the tests) see WHY, not just what.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GcDecision {
    /// The `active.json` target.
    KeepActive,
    /// Referenced by an active-build chunk marker.
    KeepMarkerReferenced,
    /// Newest observed write is younger than the age floor.
    KeepNewerThanMinAge,
    /// No write could be observed and the age floor is nonzero; deletable
    /// only with a zero age floor.
    KeepAgeUnknown,
    /// Not protected by anything above.
    Delete,
}

impl GcDecision {
    /// Whether this decision condemns the directory.
    #[must_use]
    pub fn is_delete(self) -> bool {
        matches!(self, Self::Delete)
    }

    /// Short human-readable reason for plan output.
    #[must_use]
    pub fn describe(self) -> &'static str {
        match self {
            Self::KeepActive => "active build",
            Self::KeepMarkerReferenced => "referenced by active chunk markers",
            Self::KeepNewerThanMinAge => "newer than the age floor",
            Self::KeepAgeUnknown => "age unknown (kept while the age floor is nonzero)",
            Self::Delete => "unreferenced and past the age floor",
        }
    }
}

/// One build directory's planned (and, after an applied run, executed) fate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GcDirectory {
    /// Directory name directly under `builds/`.
    pub dir_name: String,
    /// Newest observed write, as probed for the plan.
    pub newest_write: Option<SystemTime>,
    /// Whether a completeness manifest was observed (see
    /// [`GcCandidate::sealed`]).
    pub sealed: bool,
    /// The plan's decision for this directory.
    pub decision: GcDecision,
    /// Objects deleted from this directory; `Some` only on an applied run of
    /// a condemned directory.
    pub deleted_objects: Option<u64>,
}

/// The full result of one GC run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexGcOutcome {
    /// The `active.json` target (`builds/{id}`), or `None` when the dataset
    /// has never published — in which case only the age floor protects
    /// in-flight work, so an operator should not apply with a zero floor.
    pub active_build_dir: Option<String>,
    /// Every `builds/` child directory with its decision.
    pub directories: Vec<GcDirectory>,
    /// Whether deletions were executed (vs a dry-run plan).
    pub applied: bool,
}

/// Pure decision core: applies the keep rules to every candidate.
#[must_use]
pub fn plan_index_gc(
    active_dir_name: Option<&str>,
    marker_referenced_dir_names: &BTreeSet<String>,
    candidates: &[GcCandidate],
    min_age: Duration,
    now: SystemTime,
) -> Vec<GcDirectory> {
    candidates
        .iter()
        .map(|candidate| {
            let decision = if Some(candidate.dir_name.as_str()) == active_dir_name {
                GcDecision::KeepActive
            } else if marker_referenced_dir_names.contains(&candidate.dir_name) {
                GcDecision::KeepMarkerReferenced
            } else if min_age == Duration::ZERO {
                GcDecision::Delete
            } else {
                match candidate.newest_write {
                    None => GcDecision::KeepAgeUnknown,
                    Some(newest_write) => {
                        // A write in the future (clock skew) reads as age
                        // zero, which keeps the directory — the safe side.
                        let age = now.duration_since(newest_write).unwrap_or(Duration::ZERO);
                        if age < min_age {
                            GcDecision::KeepNewerThanMinAge
                        } else {
                            GcDecision::Delete
                        }
                    }
                }
            };
            GcDirectory {
                dir_name: candidate.dir_name.clone(),
                newest_write: candidate.newest_write,
                sealed: candidate.sealed,
                decision,
                deleted_objects: None,
            }
        })
        .collect()
}

/// Plans — and with `apply` executes — one garbage collection of the given
/// index root. Dry-run by default: `apply == false` deletes nothing.
///
/// # Errors
///
/// Returns an error when the active pointer, a listing, or a chunk marker
/// cannot be read, or (applied runs) when a deletion fails. A failed applied
/// run is safe to re-run: deletion is idempotent and the plan is recomputed
/// from what still exists.
pub async fn run_index_gc(
    index_root: &Storage,
    min_age: Duration,
    apply: bool,
) -> Result<IndexGcOutcome, IndexError> {
    let now = SystemTime::now();
    let active_build_dir = read_active_pointer(index_root)
        .await?
        .map(|pointer| pointer.build_dir);
    let active_dir_name = active_build_dir
        .as_deref()
        .and_then(|build_dir| build_dir.strip_prefix("builds/"))
        .map(str::to_owned);

    let marker_referenced_dir_names = match &active_dir_name {
        Some(active_dir_name) => marker_referenced_dir_names(index_root, active_dir_name).await?,
        None => BTreeSet::new(),
    };

    let builds_listing = index_root.list_dir(BUILDS_PREFIX).await?;
    let mut candidates = Vec::with_capacity(builds_listing.directories.len());
    for dir_name in builds_listing.directories {
        candidates.push(probe_candidate(index_root, dir_name).await?);
    }

    let mut directories = plan_index_gc(
        active_dir_name.as_deref(),
        &marker_referenced_dir_names,
        &candidates,
        min_age,
        now,
    );
    if apply {
        for directory in &mut directories {
            if !directory.decision.is_delete() {
                continue;
            }
            // Best-effort close of the plan→delete window: a condemned
            // dormant build can be finalize+published while earlier
            // deletions run, so re-read the pointer immediately before each
            // deletion and never delete what is active NOW.
            let republished = read_active_pointer(index_root)
                .await?
                .is_some_and(|pointer| {
                    pointer.build_dir.strip_prefix("builds/") == Some(directory.dir_name.as_str())
                });
            if republished {
                directory.decision = GcDecision::KeepActive;
                continue;
            }
            let deleted = index_root
                .delete_prefix(&format!("{BUILDS_PREFIX}/{}", directory.dir_name))
                .await?;
            directory.deleted_objects = Some(deleted);
        }
    }

    Ok(IndexGcOutcome {
        active_build_dir,
        directories,
        applied: apply,
    })
}

/// Directories OUTSIDE the active build named by its chunk markers.
///
/// `ChunkMarker::attempt_prefix` is build-dir-relative by contract, so a
/// normal marker contributes nothing here; an index-root-relative
/// `builds/...` prefix names a foreign directory this GC must never delete.
async fn marker_referenced_dir_names(
    index_root: &Storage,
    active_dir_name: &str,
) -> Result<BTreeSet<String>, IndexError> {
    let markers_listing = index_root
        .list_dir(&format!("{BUILDS_PREFIX}/{active_dir_name}/markers/chunks"))
        .await?;
    let mut referenced = BTreeSet::new();
    for marker_object in &markers_listing.objects {
        let marker: ChunkMarker =
            index_root
                .get_json(&marker_object.key)
                .await?
                .ok_or_else(|| IndexError::MissingRequiredArtifact {
                    root: index_root.describe(),
                    artifact: marker_object.key.clone(),
                })?;
        if let Some(index_root_relative) = marker.attempt_prefix.strip_prefix("builds/") {
            let dir_name = index_root_relative
                .split('/')
                .next()
                .unwrap_or(index_root_relative);
            if !dir_name.is_empty() {
                referenced.insert(dir_name.to_owned());
            }
        }
    }
    Ok(referenced)
}

/// Probes one candidate: its newest write among top-level objects (plan,
/// manifest, revision, legacy completion markers) and chunk markers, plus
/// whether a completeness manifest is present. Both are exact-prefix
/// delimiter listings with small counts by construction.
async fn probe_candidate(
    index_root: &Storage,
    dir_name: String,
) -> Result<GcCandidate, IndexError> {
    let top_level = index_root
        .list_dir(&format!("{BUILDS_PREFIX}/{dir_name}"))
        .await?;
    let markers = index_root
        .list_dir(&format!("{BUILDS_PREFIX}/{dir_name}/markers/chunks"))
        .await?;
    let manifest_key = format!("{BUILDS_PREFIX}/{dir_name}/manifest.json");
    let sealed = top_level
        .objects
        .iter()
        .any(|object| object.key == manifest_key);
    let newest_write = top_level
        .objects
        .iter()
        .chain(markers.objects.iter())
        .map(|object| object.last_modified)
        .max();
    Ok(GcCandidate {
        dir_name,
        newest_write,
        sealed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAY: Duration = Duration::from_hours(24);

    fn candidate(dir_name: &str, age: Option<Duration>, now: SystemTime) -> GcCandidate {
        GcCandidate {
            dir_name: dir_name.to_owned(),
            newest_write: age.map(|age| now - age),
            sealed: false,
        }
    }

    #[test]
    fn plan_keeps_active_referenced_young_and_unknown_dirs_and_deletes_the_rest() {
        let now = SystemTime::now();
        let referenced = BTreeSet::from(["adopted".to_owned()]);
        let candidates = [
            candidate("active", None, now),
            candidate("adopted", Some(30 * DAY), now),
            candidate("young", Some(DAY), now),
            candidate("unknown-age", None, now),
            candidate("dead", Some(10 * DAY), now),
        ];

        let plan = plan_index_gc(Some("active"), &referenced, &candidates, 7 * DAY, now);
        let decisions: Vec<(&str, GcDecision)> = plan
            .iter()
            .map(|directory| (directory.dir_name.as_str(), directory.decision))
            .collect();
        assert_eq!(
            decisions,
            vec![
                ("active", GcDecision::KeepActive),
                ("adopted", GcDecision::KeepMarkerReferenced),
                ("young", GcDecision::KeepNewerThanMinAge),
                ("unknown-age", GcDecision::KeepAgeUnknown),
                ("dead", GcDecision::Delete),
            ]
        );
    }

    #[test]
    fn zero_age_floor_disables_the_age_guard_but_never_the_active_or_marker_guards() {
        let now = SystemTime::now();
        let referenced = BTreeSet::from(["adopted".to_owned()]);
        let candidates = [
            candidate("active", None, now),
            candidate("adopted", Some(DAY), now),
            candidate("young", Some(Duration::from_mins(1)), now),
            candidate("unknown-age", None, now),
        ];

        let plan = plan_index_gc(
            Some("active"),
            &referenced,
            &candidates,
            Duration::ZERO,
            now,
        );
        let decisions: Vec<(&str, GcDecision)> = plan
            .iter()
            .map(|directory| (directory.dir_name.as_str(), directory.decision))
            .collect();
        assert_eq!(
            decisions,
            vec![
                ("active", GcDecision::KeepActive),
                ("adopted", GcDecision::KeepMarkerReferenced),
                ("young", GcDecision::Delete),
                ("unknown-age", GcDecision::Delete),
            ]
        );
    }

    #[test]
    fn a_future_write_reads_as_age_zero_and_is_kept() {
        let now = SystemTime::now();
        let candidates = [GcCandidate {
            dir_name: "skewed".to_owned(),
            newest_write: Some(now + DAY),
            sealed: false,
        }];
        let plan = plan_index_gc(None, &BTreeSet::new(), &candidates, 7 * DAY, now);
        assert_eq!(plan[0].decision, GcDecision::KeepNewerThanMinAge);
    }
}
