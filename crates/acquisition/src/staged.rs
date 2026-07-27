//! The staged-acquisition kernel: a frozen plan, chunk-scoped
//! mini-acquisitions, and a convergent finalize that seals the parent
//! manifest.
//!
//! A staged acquisition splits its exact-file selection into contiguous
//! FILE-RANGE chunks, frozen in the plan. Each chunk runs as its own complete
//! mini-acquisition under a chunk-scoped id ([`chunk_acquisition_id`]), so it
//! reuses the whole transfer kernel — batch checkpointing, revision pinning,
//! and a sealed per-chunk manifest that doubles as the chunk's durable
//! completion marker (exact-key read, never listed). Objects land at shared
//! revision-addressed keys, so chunks never conflict and losing attempts
//! converge. [`finalize_staged_acquisition`] verifies every chunk manifest
//! against the plan and seals the PARENT manifest create-if-absent.

use serde::{Deserialize, Serialize};
use pareto_storage::Storage;

use crate::domain::{
    ACQUISITION_MANIFEST_VERSION, AcquiredObject, AcquisitionManifest,
    HuggingFaceAcquisitionRequest, HuggingFaceRepoType, ValidatedHuggingFaceAcquisitionRequest,
    validate_acquisition_manifest,
};
use crate::error::AcquisitionError;
use crate::hugging_face::{
    acquisition_manifest_key, publish_completion_manifest, raw_object_root_key,
    validate_completed_manifest,
};

/// Version of the serialized [`AcquisitionPlan`].
pub const ACQUISITION_PLAN_VERSION: u32 = 1;

/// Files per staged chunk unless overridden: large enough that per-chunk
/// overhead (state churn, marker writes) stays negligible, small enough that
/// a Spot reclaim near a chunk's end re-downloads only minutes of work and a
/// handful of workers spread evenly over a mid-sized selection.
pub const DEFAULT_TARGET_CHUNK_FILES: u64 = 500;

/// One contiguous file range of the frozen selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcquisitionChunkRange {
    /// Position in the plan's chunk list; names the chunk's scoped id.
    pub chunk_index: u32,
    /// First file position (into [`AcquisitionPlan::files`]).
    pub start_position: u64,
    /// One past the last file position.
    pub end_position_exclusive: u64,
}

/// The frozen inputs of one staged acquisition. Written create-if-absent at
/// [`acquisition_plan_key`] by the plan step; a resubmission with different
/// inputs fails loud instead of silently mixing selections (the durable
/// analogue of the transfer kernel's state validation). The chunk partition
/// is frozen WITH the plan so a later grain-knob change can never re-derive
/// different ranges mid-acquisition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcquisitionPlan {
    pub version: u32,
    pub acquisition_id: String,
    pub repo_id: String,
    pub repo_type: HuggingFaceRepoType,
    /// The PINNED commit (40 hex): staged chunks transfer independently, so
    /// the revision must be immutable before any chunk starts — a branch or
    /// tag could move between chunks.
    pub revision: String,
    /// The full canonicalized (sorted, validated) file selection. Chunk
    /// ranges index into this list.
    pub files: Vec<String>,
    /// The frozen contiguous partition of [`Self::files`].
    pub chunk_ranges: Vec<AcquisitionChunkRange>,
}

impl AcquisitionPlan {
    /// The chunk-scoped mini-acquisition request of one frozen range.
    ///
    /// # Errors
    ///
    /// Returns [`AcquisitionError::InvalidRequest`] when the range does not
    /// lie inside the plan's file list (a plan/step mismatch — the caller
    /// handed a range from a different plan).
    pub fn chunk_request(
        &self,
        range: AcquisitionChunkRange,
    ) -> Result<ValidatedHuggingFaceAcquisitionRequest, AcquisitionError> {
        let start = usize::try_from(range.start_position).unwrap_or(usize::MAX);
        let end = usize::try_from(range.end_position_exclusive).unwrap_or(usize::MAX);
        if start >= end || end > self.files.len() {
            return Err(AcquisitionError::InvalidRequest {
                detail: format!(
                    "chunk {} range {start}..{end} does not lie inside the plan's {} files",
                    range.chunk_index,
                    self.files.len()
                ),
            });
        }
        HuggingFaceAcquisitionRequest {
            acquisition_id: chunk_acquisition_id(&self.acquisition_id, range.chunk_index),
            repo_id: self.repo_id.clone(),
            repo_type: self.repo_type,
            revision: self.revision.clone(),
            files: self.files[start..end].to_vec(),
        }
        .normalized()
    }

    /// The parent (whole-selection) request this plan freezes.
    ///
    /// # Errors
    ///
    /// Returns [`AcquisitionError::InvalidRequest`] when the frozen fields no
    /// longer validate (a hand-edited plan object).
    pub fn parent_request(
        &self,
    ) -> Result<ValidatedHuggingFaceAcquisitionRequest, AcquisitionError> {
        HuggingFaceAcquisitionRequest {
            acquisition_id: self.acquisition_id.clone(),
            repo_id: self.repo_id.clone(),
            repo_type: self.repo_type,
            revision: self.revision.clone(),
            files: self.files.clone(),
        }
        .normalized()
    }
}

/// Storage key of the frozen [`AcquisitionPlan`].
#[must_use]
pub fn acquisition_plan_key(acquisition_id: &str) -> String {
    format!("acquisitions/{acquisition_id}/plan.json")
}

/// Storage key of the requested-file list staged at SUBMISSION time. The
/// staged workflow copies the job spec into every activity input, so a spec
/// carrying tens of thousands of paths would blow Temporal's gRPC message
/// limit the moment its chunks fan out — the list lives here and the spec
/// carries only this pointer.
#[must_use]
pub fn requested_files_key(acquisition_id: &str) -> String {
    format!("acquisitions/{acquisition_id}/requested-files.json")
}

/// The chunk-scoped acquisition id of one staged chunk: a flat sibling of the
/// parent id (ids cannot contain `/`), so the chunk's state and sealed
/// manifest live under their own `acquisitions/` prefix while remaining
/// derivable from the parent id and chunk index alone.
#[must_use]
pub fn chunk_acquisition_id(acquisition_id: &str, chunk_index: u32) -> String {
    format!("{acquisition_id}--chunk-{chunk_index:05}")
}

/// Rejects a revision that is not a pinned 40-hex commit. Staged chunks
/// transfer independently, so a movable ref (branch, tag) could resolve to
/// different commits per chunk — the plan refuses it up front.
///
/// # Errors
///
/// Returns [`AcquisitionError::InvalidRequest`] for anything but a lowercase
/// 40-character hex commit sha.
pub fn validate_pinned_revision(revision: &str) -> Result<(), AcquisitionError> {
    if revision.len() != 40
        || !revision
            .chars()
            .all(|character| character.is_ascii_hexdigit() && !character.is_ascii_uppercase())
    {
        return Err(AcquisitionError::InvalidRequest {
            detail: format!(
                "staged acquisition requires a pinned 40-hex commit revision, got {revision:?} — \
                 chunks transfer independently, so a movable ref could mix commits"
            ),
        });
    }
    Ok(())
}

/// Near-equal contiguous covering partition of `total_files` into chunks of
/// about `target_chunk_files` (at least one chunk; every file in exactly one
/// range).
#[must_use]
pub fn partition_files_into_chunks(
    total_files: u64,
    target_chunk_files: u64,
) -> Vec<AcquisitionChunkRange> {
    if total_files == 0 {
        return Vec::new();
    }
    let chunk_count = total_files.div_ceil(target_chunk_files.max(1)).max(1);
    let base_size = total_files / chunk_count;
    let oversized_chunks = total_files % chunk_count;
    let mut ranges = Vec::with_capacity(usize::try_from(chunk_count).unwrap_or_default());
    let mut next_start = 0_u64;
    for chunk_index in 0..chunk_count {
        let size = base_size + u64::from(chunk_index < oversized_chunks);
        ranges.push(AcquisitionChunkRange {
            chunk_index: u32::try_from(chunk_index).unwrap_or(u32::MAX),
            start_position: next_start,
            end_position_exclusive: next_start + size,
        });
        next_start += size;
    }
    ranges
}

/// Freezes `proposed` at the plan key create-if-absent and returns the frozen
/// plan — `proposed` itself when this call created it, or the adopted winner
/// when a concurrent (or earlier) plan step froze the identical plan first.
///
/// # Errors
///
/// Returns [`AcquisitionError::StateConflict`] when a DIFFERENT plan is
/// already frozen under this acquisition id, or [`AcquisitionError::Storage`]
/// on storage failure.
pub async fn freeze_acquisition_plan(
    storage: &Storage,
    proposed: AcquisitionPlan,
) -> Result<AcquisitionPlan, AcquisitionError> {
    let plan_key = acquisition_plan_key(&proposed.acquisition_id);
    storage.put_json_if_absent(&plan_key, &proposed).await?;
    let frozen = storage
        .get_json::<AcquisitionPlan>(&plan_key)
        .await?
        .ok_or_else(|| AcquisitionError::StateConflict {
            acquisition_id: proposed.acquisition_id.clone(),
            detail: "the frozen plan disappeared right after creation".to_owned(),
        })?;
    if frozen != proposed {
        return Err(AcquisitionError::StateConflict {
            acquisition_id: proposed.acquisition_id,
            detail: "a frozen plan for this acquisition id describes a different source, \
                     revision, file selection, or partition"
                .to_owned(),
        });
    }
    Ok(frozen)
}

/// Loads the frozen plan a chunk or finalize step works from.
///
/// # Errors
///
/// Returns [`AcquisitionError::StateConflict`] when no plan is frozen (a
/// chunk delivered before its plan step — an orchestration defect) or the
/// frozen plan names a different acquisition id.
pub async fn read_frozen_acquisition_plan(
    storage: &Storage,
    acquisition_id: &str,
) -> Result<AcquisitionPlan, AcquisitionError> {
    let plan = storage
        .get_json::<AcquisitionPlan>(&acquisition_plan_key(acquisition_id))
        .await?
        .ok_or_else(|| AcquisitionError::StateConflict {
            acquisition_id: acquisition_id.to_owned(),
            detail: "no frozen plan exists for this acquisition".to_owned(),
        })?;
    if plan.acquisition_id != acquisition_id {
        return Err(AcquisitionError::StateConflict {
            acquisition_id: acquisition_id.to_owned(),
            detail: format!(
                "the frozen plan names acquisition {:?}",
                plan.acquisition_id
            ),
        });
    }
    Ok(plan)
}

/// Verifies every chunk's sealed manifest against the plan and seals the
/// PARENT completion manifest create-if-absent. Convergent: an already-sealed
/// parent manifest is validated and returned; re-running after success is a
/// no-op.
///
/// # Errors
///
/// Returns [`AcquisitionError::StateConflict`] when a chunk manifest is
/// missing (its chunk step has not sealed — an orchestration defect at
/// finalize time) or describes a different request/revision than the plan
/// froze, and [`AcquisitionError::Storage`] on storage failure.
pub async fn finalize_staged_acquisition(
    storage: &Storage,
    plan: &AcquisitionPlan,
) -> Result<AcquisitionManifest, AcquisitionError> {
    let parent_request = plan.parent_request()?;
    let parent_manifest_key = acquisition_manifest_key(&plan.acquisition_id);
    if let Some(existing_manifest) = storage
        .get_json::<AcquisitionManifest>(&parent_manifest_key)
        .await?
    {
        validate_completed_manifest(&parent_request, &existing_manifest)?;
        return Ok(existing_manifest);
    }

    // The plan's files are globally sorted and the ranges are contiguous, so
    // concatenating each (internally sorted) chunk manifest in chunk order
    // yields the sorted parent object list.
    let mut objects: Vec<AcquiredObject> = Vec::with_capacity(plan.files.len());
    for range in &plan.chunk_ranges {
        let chunk_request = plan.chunk_request(*range)?;
        let chunk_manifest_key = acquisition_manifest_key(&chunk_request.acquisition_id);
        let chunk_manifest = storage
            .get_json::<AcquisitionManifest>(&chunk_manifest_key)
            .await?
            .ok_or_else(|| AcquisitionError::StateConflict {
                acquisition_id: plan.acquisition_id.clone(),
                detail: format!(
                    "chunk {} has no sealed manifest at {chunk_manifest_key:?}",
                    range.chunk_index
                ),
            })?;
        validate_completed_manifest(&chunk_request, &chunk_manifest)?;
        if chunk_manifest.resolved_revision != plan.revision {
            return Err(AcquisitionError::StateConflict {
                acquisition_id: plan.acquisition_id.clone(),
                detail: format!(
                    "chunk {} resolved revision {:?} differs from the plan's pinned {:?}",
                    range.chunk_index, chunk_manifest.resolved_revision, plan.revision
                ),
            });
        }
        objects.extend(chunk_manifest.objects);
    }

    let total_bytes = objects.iter().map(|object| object.size_bytes).sum();
    let manifest = AcquisitionManifest {
        version: ACQUISITION_MANIFEST_VERSION,
        acquisition_id: plan.acquisition_id.clone(),
        repo_id: plan.repo_id.clone(),
        repo_type: plan.repo_type,
        requested_revision: plan.revision.clone(),
        resolved_revision: plan.revision.clone(),
        storage_root: storage.describe(),
        object_root_key: raw_object_root_key(&plan.repo_id, &plan.revision),
        objects,
        total_bytes,
    };
    validate_acquisition_manifest(&manifest)?;
    publish_completion_manifest(storage, &parent_manifest_key, &manifest).await?;
    Ok(manifest)
}

#[cfg(test)]
mod tests {

    use super::*;

    const PINNED_REVISION: &str = "0123456789abcdef0123456789abcdef01234567";

    fn plan_with_files(files: &[&str], target_chunk_files: u64) -> AcquisitionPlan {
        let files: Vec<String> = files.iter().map(|file| (*file).to_owned()).collect();
        let chunk_ranges = partition_files_into_chunks(files.len() as u64, target_chunk_files);
        AcquisitionPlan {
            version: ACQUISITION_PLAN_VERSION,
            acquisition_id: "staged_full".to_owned(),
            repo_id: "org/repo".to_owned(),
            repo_type: HuggingFaceRepoType::Dataset,
            revision: PINNED_REVISION.to_owned(),
            files,
            chunk_ranges,
        }
    }

    #[test]
    fn partition_covers_every_file_exactly_once_with_near_equal_chunks() {
        let ranges = partition_files_into_chunks(11, 4);
        assert_eq!(ranges.len(), 3);
        assert_eq!(ranges[0].start_position, 0);
        assert_eq!(ranges.last().expect("non-empty").end_position_exclusive, 11);
        for adjacent in ranges.windows(2) {
            assert_eq!(
                adjacent[0].end_position_exclusive,
                adjacent[1].start_position
            );
        }
        let sizes: Vec<u64> = ranges
            .iter()
            .map(|range| range.end_position_exclusive - range.start_position)
            .collect();
        assert_eq!(sizes.iter().sum::<u64>(), 11);
        assert!(sizes.iter().all(|&size| size == 3 || size == 4));
        assert!(partition_files_into_chunks(0, 4).is_empty());
    }

    #[test]
    fn chunk_ids_are_flat_valid_siblings_of_the_parent() {
        let chunk_id = chunk_acquisition_id("robot_dataset", 3);
        assert_eq!(chunk_id, "robot_dataset--chunk-00003");
        // The chunk id must survive the request validator's charset rule.
        assert!(chunk_id.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '-' | '_')
        }));
    }

    #[test]
    fn only_pinned_forty_hex_revisions_are_plannable() {
        assert!(validate_pinned_revision(PINNED_REVISION).is_ok());
        assert!(validate_pinned_revision("main").is_err());
        assert!(validate_pinned_revision(&PINNED_REVISION.to_uppercase()).is_err());
        assert!(validate_pinned_revision("01234567").is_err());
    }

    #[tokio::test]
    async fn freezing_adopts_an_identical_winner_and_rejects_a_different_plan() {
        let storage_directory = tempfile::tempdir().expect("storage tempdir");
        let storage = Storage::open_local_for_tests(storage_directory.path());
        let plan = plan_with_files(&["a", "b", "c"], 2);

        let frozen = freeze_acquisition_plan(&storage, plan.clone())
            .await
            .expect("first freeze");
        assert_eq!(frozen, plan);
        let adopted = freeze_acquisition_plan(&storage, plan.clone())
            .await
            .expect("identical re-freeze adopts the winner");
        assert_eq!(adopted, plan);

        let mut different_plan = plan.clone();
        different_plan.files.push("d".to_owned());
        different_plan.chunk_ranges = partition_files_into_chunks(4, 2);
        assert!(matches!(
            freeze_acquisition_plan(&storage, different_plan).await,
            Err(AcquisitionError::StateConflict { .. })
        ));
        assert_eq!(
            read_frozen_acquisition_plan(&storage, "staged_full")
                .await
                .expect("read back"),
            plan
        );
    }

    #[tokio::test]
    async fn finalize_composes_the_parent_manifest_from_chunk_manifests_and_seals_once() {
        let storage_directory = tempfile::tempdir().expect("storage tempdir");
        let storage = Storage::open_local_for_tests(storage_directory.path());
        let plan = plan_with_files(&["data/a", "data/b", "meta/c"], 2);

        // Seal each chunk's manifest the way a completed chunk step would.
        for range in &plan.chunk_ranges {
            let chunk_request = plan.chunk_request(*range).expect("chunk request");
            let objects: Vec<AcquiredObject> = chunk_request
                .files
                .iter()
                .map(|source_path| AcquiredObject {
                    source_path: source_path.clone(),
                    storage_key: format!(
                        "{}/{source_path}",
                        raw_object_root_key(&plan.repo_id, &plan.revision)
                    ),
                    size_bytes: 7,
                })
                .collect();
            let chunk_manifest = AcquisitionManifest {
                version: ACQUISITION_MANIFEST_VERSION,
                acquisition_id: chunk_request.acquisition_id.clone(),
                repo_id: plan.repo_id.clone(),
                repo_type: plan.repo_type,
                requested_revision: plan.revision.clone(),
                resolved_revision: plan.revision.clone(),
                storage_root: storage.describe(),
                object_root_key: raw_object_root_key(&plan.repo_id, &plan.revision),
                total_bytes: objects.iter().map(|object| object.size_bytes).sum(),
                objects,
            };
            storage
                .put_json(
                    &acquisition_manifest_key(&chunk_request.acquisition_id),
                    &chunk_manifest,
                )
                .await
                .expect("seal chunk manifest");
        }

        let manifest = finalize_staged_acquisition(&storage, &plan)
            .await
            .expect("finalize");
        assert_eq!(manifest.acquisition_id, "staged_full");
        assert_eq!(manifest.objects.len(), 3);
        assert_eq!(manifest.total_bytes, 21);
        assert_eq!(
            manifest
                .objects
                .iter()
                .map(|object| object.source_path.as_str())
                .collect::<Vec<_>>(),
            vec!["data/a", "data/b", "meta/c"]
        );

        // Re-running converges on the sealed manifest.
        let again = finalize_staged_acquisition(&storage, &plan)
            .await
            .expect("idempotent finalize");
        assert_eq!(again, manifest);
    }

    #[tokio::test]
    async fn finalize_fails_loud_on_a_missing_chunk_manifest() {
        let storage_directory = tempfile::tempdir().expect("storage tempdir");
        let storage = Storage::open_local_for_tests(storage_directory.path());
        let plan = plan_with_files(&["data/a", "data/b", "meta/c"], 2);
        assert!(matches!(
            finalize_staged_acquisition(&storage, &plan).await,
            Err(AcquisitionError::StateConflict { .. })
        ));
    }
}
