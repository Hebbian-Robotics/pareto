//! Pure identity and partitioning core for the staged ingest workflow.
//!
//! A staged build's directory is a content address: the canonical hash of
//! everything that determines the build's bytes — the ingest spec, the embed
//! model, and the source dataset revision. Identical resubmission therefore
//! lands in the SAME `builds/{hash}` directory and resumes off its durable
//! chunk markers by construction; a changed spec (or an explicit rebuild
//! salt) hashes elsewhere and starts clean. This one rule replaces cross-run
//! build-dir adoption entirely.
//!
//! Everything here is pure data → data; the effect shell (activities and the
//! CLI) call these functions with explicit inputs.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::publish::BUILDS_DIR_NAME;

/// Bump when the identity's meaning changes (fields added/removed/reordered
/// or semantics altered) so old and new writers never share a directory.
const INGEST_IDENTITY_VERSION: u32 = 1;

/// Number of hex characters of the SHA-256 kept for the build directory name.
/// 16 hex chars = 64 bits: collision-free for any realistic build count while
/// keeping directory names readable.
const INGEST_HASH_HEX_LENGTH: usize = 16;

/// Everything that determines a staged ingest build's output bytes.
///
/// Serialization order is the canonical form (the struct is versioned via
/// [`INGEST_IDENTITY_VERSION`]); every field must be deterministic data —
/// no timestamps, run ids, or attempt ids.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IngestBuildIdentity {
    /// Identity schema version; changing the struct requires bumping it.
    pub identity_version: u32,
    /// The catalog dataset id the build serves.
    pub dataset_id: String,
    /// Immutable fingerprint of the source dataset: the upstream revision for
    /// acquired datasets, or the dataset root URI for path-registered ones.
    pub source_fingerprint: String,
    /// Embedding model identifier (e.g. the SigLIP checkpoint name).
    pub embed_model_id: String,
    /// Embedding vector dimensionality.
    pub embed_dimensions: u32,
    /// Frames sampled per second of episode video.
    pub sample_fps: f64,
    /// Longest frame edge presented to the embedder.
    pub frame_max_dim: u32,
    /// Cameras selected for the build, sorted so selection order is
    /// irrelevant to identity. `None` = the dataset's own camera default.
    pub cameras: Option<Vec<String>>,
    /// Explicit episode selection, verbatim from the spec (`None` = every
    /// episode). Order is kept as submitted: it moves chunk boundaries but
    /// never the merged content, so a reordered list merely hashes to a
    /// sibling build directory.
    pub episodes: Option<Vec<u32>>,
    /// Episode-selection knobs, verbatim from the spec.
    pub max_episodes: Option<u64>,
    pub max_episodes_per_task: Option<u64>,
    pub sample_strategy: Option<String>,
    /// Stamped by serve at admission when `overwrite=true`: forces a fresh
    /// directory for an intentional rebuild of an unchanged spec.
    pub rebuild_salt: Option<String>,
}

impl IngestBuildIdentity {
    /// Canonicalizes the mutable-order parts (cameras) and stamps the version.
    #[must_use]
    pub fn canonicalized(mut self) -> Self {
        self.identity_version = INGEST_IDENTITY_VERSION;
        if let Some(cameras) = &mut self.cameras {
            cameras.sort_unstable();
        }
        self
    }
}

/// The content address of one staged ingest build.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestHash(String);

impl IngestHash {
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Hashes the canonical identity into the build's content address.
///
/// The canonical form is the identity's JSON serialization (field order is
/// the struct's declaration order, versioned by [`INGEST_IDENTITY_VERSION`]).
#[must_use]
pub fn canonical_ingest_hash(identity: &IngestBuildIdentity) -> IngestHash {
    let canonical_identity = identity.clone().canonicalized();
    let canonical_json = serde_json::to_vec(&canonical_identity)
        .expect("IngestBuildIdentity serialization cannot fail: plain data fields");
    let digest = Sha256::digest(&canonical_json);
    let mut full_hex = String::with_capacity(digest.len() * 2);
    for digest_byte in digest {
        use std::fmt::Write as _;
        write!(full_hex, "{digest_byte:02x}").expect("writing hex into a String cannot fail");
    }
    full_hex.truncate(INGEST_HASH_HEX_LENGTH);
    IngestHash(full_hex)
}

/// The content-addressed build directory (relative to the index root).
#[must_use]
pub fn build_dir_for_ingest_hash(ingest_hash: &IngestHash) -> String {
    format!("{BUILDS_DIR_NAME}/{}", ingest_hash.as_str())
}

/// Default episode count per staged chunk: sized so one chunk retry costs
/// tens of minutes of embedding, never days — small enough that losing an
/// attempt is cheap, large enough that per-chunk overhead (plan reads, lance
/// table creation) stays negligible.
pub const DEFAULT_TARGET_CHUNK_EPISODES: u64 = 250;

/// One contiguous chunk of episodes: the staged workflow's unit of work,
/// retry, and durability. Ranges (not hash partitions) so the merge can
/// converge with range row-count checks and range deletes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodeChunk {
    /// Position in the plan's chunk list; names the marker key.
    pub chunk_index: u32,
    /// First episode position (into the plan's selected-episode list).
    pub start_position: u64,
    /// One past the last episode position.
    pub end_position_exclusive: u64,
}

impl EpisodeChunk {
    #[must_use]
    pub fn episode_count(&self) -> u64 {
        self.end_position_exclusive - self.start_position
    }
}

/// Partitions `total_episodes` into contiguous chunks of at most
/// `target_chunk_size`, sized so the last chunk is never pathologically
/// small (the remainder is spread across the final chunks).
#[must_use]
pub fn partition_episode_chunks(total_episodes: u64, target_chunk_size: u64) -> Vec<EpisodeChunk> {
    assert!(target_chunk_size > 0, "chunk size must be positive");
    if total_episodes == 0 {
        return Vec::new();
    }
    let chunk_count =
        u32::try_from(total_episodes.div_ceil(target_chunk_size)).expect("chunk count fits in u32");
    chunk_ranges_for_chunk_count(total_episodes, chunk_count)
}

/// The chunk ranges of a plan frozen with exactly `chunk_count` chunks — the
/// form used when ADOPTING a frozen plan, where the count (not the target
/// size that produced it) is the durable fact. Every resubmission derives
/// the identical ranges from `(selection length, chunk_count)` alone.
#[must_use]
pub fn chunk_ranges_for_chunk_count(total_episodes: u64, chunk_count: u32) -> Vec<EpisodeChunk> {
    if chunk_count == 0 {
        assert_eq!(
            total_episodes, 0,
            "a non-empty selection needs at least one chunk"
        );
        return Vec::new();
    }
    let chunk_count_wide = u64::from(chunk_count);
    assert!(
        chunk_count_wide <= total_episodes,
        "a frozen plan never holds more chunks ({chunk_count_wide}) than episodes \
         ({total_episodes})"
    );
    let base_size = total_episodes / chunk_count_wide;
    let oversized_chunk_count = total_episodes % chunk_count_wide;

    let mut chunks = Vec::with_capacity(chunk_count as usize);
    let mut next_start = 0_u64;
    for chunk_index in 0..chunk_count {
        let chunk_size = if u64::from(chunk_index) < oversized_chunk_count {
            base_size + 1
        } else {
            base_size
        };
        chunks.push(EpisodeChunk {
            chunk_index,
            start_position: next_start,
            end_position_exclusive: next_start + chunk_size,
        });
        next_start += chunk_size;
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_identity() -> IngestBuildIdentity {
        IngestBuildIdentity {
            identity_version: 0, // canonicalized() stamps the real version
            dataset_id: "robot-dataset".to_owned(),
            source_fingerprint: "hf:example-org/robot-dataset@example-revision".to_owned(),
            embed_model_id: "siglip2-so400m".to_owned(),
            embed_dimensions: 1152,
            sample_fps: 0.333_333,
            frame_max_dim: 512,
            cameras: Some(vec![
                "observation.rgb.zed_link_camera_0".to_owned(),
                "observation.rgb.left_realsense_link_camera_0".to_owned(),
            ]),
            episodes: None,
            max_episodes: None,
            max_episodes_per_task: None,
            sample_strategy: Some("stratified-by-task".to_owned()),
            rebuild_salt: None,
        }
    }

    #[test]
    fn identical_specs_share_one_build_directory() {
        let first = canonical_ingest_hash(&reference_identity());
        let second = canonical_ingest_hash(&reference_identity());
        assert_eq!(first, second);
        assert_eq!(first.as_str().len(), INGEST_HASH_HEX_LENGTH);
        assert!(build_dir_for_ingest_hash(&first).starts_with("builds/"));
    }

    #[test]
    fn camera_selection_order_is_irrelevant_to_identity() {
        let mut reordered = reference_identity();
        reordered
            .cameras
            .as_mut()
            .expect("reference has cameras")
            .reverse();
        assert_eq!(
            canonical_ingest_hash(&reference_identity()),
            canonical_ingest_hash(&reordered)
        );
    }

    #[test]
    fn any_semantic_change_moves_the_build_directory() {
        let baseline = canonical_ingest_hash(&reference_identity());

        let mut salted = reference_identity();
        salted.rebuild_salt = Some("rebuild-2026-07-18".to_owned());
        assert_ne!(baseline, canonical_ingest_hash(&salted));

        let mut new_revision = reference_identity();
        new_revision.source_fingerprint = "hf:example-org/robot-dataset@deadbeef".to_owned();
        assert_ne!(baseline, canonical_ingest_hash(&new_revision));

        let mut new_model = reference_identity();
        new_model.embed_model_id = "siglip3".to_owned();
        assert_ne!(baseline, canonical_ingest_hash(&new_model));

        let mut explicit_episodes = reference_identity();
        explicit_episodes.episodes = Some(vec![0, 7, 42]);
        assert_ne!(baseline, canonical_ingest_hash(&explicit_episodes));
    }

    #[test]
    fn chunk_partition_covers_every_episode_exactly_once() {
        for (total_episodes, target_chunk_size) in [
            (0_u64, 500_u64),
            (1, 500),
            (499, 500),
            (500, 500),
            (32_246, 500),
            (20_000, 250),
        ] {
            let chunks = partition_episode_chunks(total_episodes, target_chunk_size);
            // Adopting a frozen plan must re-derive the identical ranges from
            // the durable (selection length, chunk count) pair alone.
            let adopted = chunk_ranges_for_chunk_count(
                total_episodes,
                u32::try_from(chunks.len()).expect("test chunk counts fit in u32"),
            );
            assert_eq!(chunks, adopted);
            let mut expected_next_start = 0;
            for (position, chunk) in chunks.iter().enumerate() {
                assert_eq!(chunk.chunk_index as usize, position);
                assert_eq!(chunk.start_position, expected_next_start);
                assert!(chunk.episode_count() > 0);
                assert!(chunk.episode_count() <= target_chunk_size);
                expected_next_start = chunk.end_position_exclusive;
            }
            assert_eq!(expected_next_start, total_episodes);
            if total_episodes > 0 {
                // Remainder spreading: no chunk is smaller than base size.
                let minimum = chunks.iter().map(EpisodeChunk::episode_count).min();
                let maximum = chunks.iter().map(EpisodeChunk::episode_count).max();
                assert!(maximum.unwrap() - minimum.unwrap() <= 1);
            }
        }
    }
}
