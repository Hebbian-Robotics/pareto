//! Finalize a chunked index build into ONE complete, publishable index.
//!
//! This is the staged workflow's finalize step (the durable-marker kernel):
//! every input is explicit data, unit completion is an exact-key marker read,
//! and nothing is ever listed.
//!
//! Layout inside one build directory (`builds/{build_id}/` under an index
//! root):
//!
//! ```text
//! plan.json                       frozen BuildPlan (create-if-absent + adopt-winner)
//! markers/chunks/{i:05}.json      ChunkMarker — written LAST by the winning
//!                                 attempt; a marker-ONLY prefix, read at exact
//!                                 keys, never listed
//! chunks/{i:05}/{attempt}/        immutable chunk lance db (frames.lance +
//!                                 episode_metadata.lance); the marker names the
//!                                 winning attempt prefix
//! assets/  series/                final-key artifacts, direct-written by chunks
//!                                 (episode-scoped keys, disjoint across chunks)
//! frames.lance episodes.lance episode_metadata.lance
//!                                 merged tables — finalize is their only writer
//! manifest.json                   the seal, written LAST
//! ```
//!
//! Convergence story, per step: the merged frames table is
//! ensure-by-row-count (an existing table whose count equals the markers' sum
//! is reused; anything else is rebuilt with `CreateTableMode::Overwrite` from
//! the immutable chunk tables); episodes and episode-metadata are
//! overwrite-of-rederivable; the ANN build checks for an existing index; the
//! seal re-verifies the row count immediately before committing so a
//! concurrent writer's rows can never be sealed silently.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use futures::{StreamExt, TryStreamExt};
use lancedb::query::ExecutableQuery;
use serde::{Deserialize, Serialize};
use pareto_index_core::episode_meta::IndexEpisodeMeta;
use pareto_index_core::episode_metadata_table;
use pareto_storage::{PutOutcome, Storage};

use crate::FRAMES_TABLE;
use crate::build::{IndexReport, frames_table_schema};
use crate::error::IndexError;
use crate::manifest::{IndexManifest, MANIFEST_FILE_NAME};
use crate::opened::{OpenedIndex, connect_lance};
use crate::quarantine::quarantine_budget;
use crate::step_limits::{with_step_deadline, with_step_timeout};

/// Frozen build plan at the build-directory root. Written once with
/// create-if-absent by the first writer; every later participant adopts it.
pub const BUILD_PLAN_FILE_NAME: &str = "plan.json";

/// Current [`BuildPlan::version`] written by [`freeze_build_plan`] callers.
pub const BUILD_PLAN_VERSION: u32 = 1;
/// Current [`ChunkMarker::version`] chunk writers must record.
pub const CHUNK_MARKER_VERSION: u32 = 1;

/// Merged-table frame rows buffered before one `add` commit (bulk copy with no
/// embedding backpressure, so large commits cut Lance transactions without
/// holding unbounded vector data in memory).
const FRAME_APPEND_ROWS: usize = 8_192;

/// Deadline for one opaque long finalize operation (whole-table episode
/// re-pool, ANN index build, episode ordering). Far beyond any healthy
/// duration at multi-million-row scale; fires only on a genuinely wedged
/// connection inside a library call that exposes no per-unit progress.
const LONG_STEP_DEADLINE: Duration = Duration::from_hours(6);

/// Concurrent exact-key marker reads during verification.
const MARKER_READ_CONCURRENCY: usize = 16;

/// The frozen plan of one chunked index build: how many chunks there are and
/// every dataset-level setting the merged manifest inherits. Totals are NOT
/// part of the plan — they come from the chunk markers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuildPlan {
    /// Plan schema version (guards a future format change).
    pub version: u32,
    /// Number of chunks the work was partitioned into; the markers prefix
    /// holds exactly this many entries when the build is ready to finalize.
    pub chunk_count: u32,
    /// Manifest carrying the dataset-level settings (embedding model and
    /// dimension, sample fps, cameras, preview rung, dataset root). Finalize
    /// overrides only the totals, the completeness flag, and the timestamp.
    pub manifest_template: IndexManifest,
    /// The frozen episode selection, in build order: chunk activities slice
    /// this list by their [`crate::staged::EpisodeChunk`] positions, so every
    /// attempt of every chunk works the identical episode set. Empty on
    /// legacy (pre-staged) plans, whose chunks were externally defined.
    #[serde(default)]
    pub selected_episode_indices: Vec<u32>,
    /// The content identity this build directory is addressed by; `None` on
    /// legacy plans written before content-addressed build dirs.
    #[serde(default)]
    pub ingest_identity: Option<crate::staged::IngestBuildIdentity>,
}

/// Durable record the winning attempt of one chunk writes LAST, after every
/// artifact it names is durable at its final key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkMarker {
    /// Marker schema version (guards a future format change).
    pub version: u32,
    /// This chunk's index in `0..chunk_count`.
    pub chunk_index: u32,
    /// Total number of chunks (must agree with the plan).
    pub chunk_count: u32,
    /// Build-dir-relative prefix of the winning attempt's lance database
    /// (holds `frames.lance` and `episode_metadata.lance`). Losing/zombie
    /// attempts leave unreferenced garbage under their own prefixes.
    pub attempt_prefix: String,
    /// Episodes this chunk indexed.
    pub episodes: u32,
    /// Frame rows in this chunk's `frames.lance`.
    pub frames_indexed: u64,
    /// Episodes this chunk quarantined instead of indexing.
    pub episodes_quarantined: u32,
}

/// Exact key of one chunk's completion marker.
#[must_use]
pub fn chunk_marker_key(chunk_index: u32) -> String {
    format!("markers/chunks/{chunk_index:05}.json")
}

/// Build-dir-relative prefix for one attempt of one chunk. `attempt_id` must
/// be unique per attempt (a UUID); the marker names the winner.
#[must_use]
pub fn chunk_attempt_prefix(chunk_index: u32, attempt_id: &str) -> String {
    format!("chunks/{chunk_index:05}/{attempt_id}")
}

/// A verified, complete chunk set: every chunk's winning attempt prefix in
/// chunk order, plus the totals the merged index must reproduce exactly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedChunkSet {
    /// Winning attempt prefixes in chunk order (`0..chunk_count`).
    pub attempt_prefixes_in_chunk_order: Vec<String>,
    /// Sum of every chunk's indexed episodes — the merged episode total.
    pub total_episodes: u32,
    /// Sum of every chunk's frame rows — the row count the merged frames
    /// table must equal exactly.
    pub total_frames_expected: u64,
    /// Sum of every chunk's quarantined episodes.
    pub total_episodes_quarantined: u32,
}

/// PURE verification of a chunk-marker set against its plan: every marker
/// present, self-consistent, and within the quarantine budget. `markers[i]`
/// is the (possibly absent) marker read at [`chunk_marker_key`]`(i)`.
///
/// # Errors
///
/// Returns [`IndexError::InvalidConfig`] naming the first missing or
/// inconsistent marker, or a quarantine total over budget.
pub fn verify_chunk_markers(
    plan: &BuildPlan,
    markers: &[Option<ChunkMarker>],
) -> Result<VerifiedChunkSet, IndexError> {
    if plan.chunk_count == 0 || markers.len() != plan.chunk_count as usize {
        return Err(IndexError::InvalidConfig {
            detail: format!(
                "chunk verification needs exactly {} marker slots, got {}",
                plan.chunk_count,
                markers.len()
            ),
        });
    }

    let mut attempt_prefixes_in_chunk_order = Vec::with_capacity(markers.len());
    let mut total_episodes: u32 = 0;
    let mut total_frames_expected: u64 = 0;
    let mut total_episodes_quarantined: u32 = 0;
    for (chunk_index, marker_slot) in (0..plan.chunk_count).zip(markers.iter()) {
        let marker = marker_slot
            .as_ref()
            .ok_or_else(|| IndexError::InvalidConfig {
                detail: format!(
                    "chunk {chunk_index} of {} has no completion marker at {}",
                    plan.chunk_count,
                    chunk_marker_key(chunk_index)
                ),
            })?;
        if marker.chunk_index != chunk_index || marker.chunk_count != plan.chunk_count {
            return Err(IndexError::InvalidConfig {
                detail: format!(
                    "marker at {} declares chunk {}/{} but the plan expects {}/{}",
                    chunk_marker_key(chunk_index),
                    marker.chunk_index,
                    marker.chunk_count,
                    chunk_index,
                    plan.chunk_count
                ),
            });
        }
        attempt_prefixes_in_chunk_order.push(marker.attempt_prefix.clone());
        total_episodes = total_episodes.saturating_add(marker.episodes);
        total_frames_expected = total_frames_expected.saturating_add(marker.frames_indexed);
        total_episodes_quarantined =
            total_episodes_quarantined.saturating_add(marker.episodes_quarantined);
    }

    let planned_episodes = total_episodes.saturating_add(total_episodes_quarantined);
    let budget = quarantine_budget(planned_episodes);
    if total_episodes_quarantined > budget {
        return Err(IndexError::InvalidConfig {
            detail: format!(
                "{total_episodes_quarantined} of {planned_episodes} episodes were quarantined, \
                 exceeding the budget of {budget}; the dataset needs attention, not publication"
            ),
        });
    }

    Ok(VerifiedChunkSet {
        attempt_prefixes_in_chunk_order,
        total_episodes,
        total_frames_expected,
        total_episodes_quarantined,
    })
}

/// Reads the frozen [`BuildPlan`] at the build-directory root.
///
/// # Errors
///
/// Returns [`IndexError::InvalidConfig`] when the plan is missing or its
/// version is unsupported, and [`IndexError::Storage`]/[`IndexError::Json`]
/// on read failures.
pub async fn read_build_plan(build_storage: &Storage) -> Result<BuildPlan, IndexError> {
    let plan: BuildPlan = build_storage
        .get_json(BUILD_PLAN_FILE_NAME)
        .await?
        .ok_or_else(|| IndexError::InvalidConfig {
            detail: format!(
                "build directory {} has no {BUILD_PLAN_FILE_NAME}; it is not a chunked build",
                build_storage.describe()
            ),
        })?;
    if plan.version != BUILD_PLAN_VERSION {
        return Err(IndexError::InvalidConfig {
            detail: format!(
                "unsupported {BUILD_PLAN_FILE_NAME} version {}; this build supports {BUILD_PLAN_VERSION}",
                plan.version
            ),
        });
    }
    Ok(plan)
}

/// The merged build's manifest: the plan's template with only the totals,
/// completeness flag, and timestamp overridden.
fn merged_manifest_from_template(
    template: &IndexManifest,
    total_episodes: u32,
    total_frames_indexed: u64,
    publication_state: pareto_index_core::IndexPublicationState,
) -> IndexManifest {
    IndexManifest {
        total_episodes,
        total_frames_indexed,
        publication_state,
        created_at_unix_secs: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
        cameras_indexed: template.cameras_indexed.clone(),
        dataset_root: template.dataset_root.clone(),
        embedding_model_id: template.embedding_model_id.clone(),
        ..*template
    }
}

/// Freezes `plan` at the build-directory root with create-if-absent; a losing
/// writer adopts the winner. Returns the plan that is now frozen.
///
/// # Errors
///
/// Returns [`IndexError::InvalidConfig`] when an already-frozen plan differs
/// from `plan` (the build dir belongs to a different configuration), and
/// [`IndexError::Storage`]/[`IndexError::Json`] on write/read failures.
pub async fn freeze_build_plan(
    build_storage: &Storage,
    plan: &BuildPlan,
) -> Result<BuildPlan, IndexError> {
    match build_storage
        .put_json_if_absent(BUILD_PLAN_FILE_NAME, plan)
        .await?
    {
        PutOutcome::Created => Ok(plan.clone()),
        PutOutcome::AlreadyExists => {
            let frozen = read_build_plan(build_storage).await?;
            if frozen.chunk_count != plan.chunk_count {
                return Err(IndexError::InvalidConfig {
                    detail: format!(
                        "build directory already holds a frozen plan with {} chunks; refusing to \
                         proceed with a {}-chunk plan (use a different build directory)",
                        frozen.chunk_count, plan.chunk_count
                    ),
                });
            }
            Ok(frozen)
        }
    }
}

/// Writes one chunk's completion marker with create-if-absent — the LAST write
/// of a chunk attempt; the first writer wins and names the winning attempt.
///
/// # Errors
///
/// Returns [`IndexError::Storage`]/[`IndexError::Json`] on write failures.
pub async fn write_chunk_marker(
    build_storage: &Storage,
    marker: &ChunkMarker,
) -> Result<PutOutcome, IndexError> {
    Ok(build_storage
        .put_json_if_absent(&chunk_marker_key(marker.chunk_index), marker)
        .await?)
}

/// Reads every chunk marker at its exact key (never listing) and returns the
/// slots in chunk order; feed the result to [`verify_chunk_markers`].
///
/// # Errors
///
/// Returns [`IndexError::Storage`]/[`IndexError::Json`] on read failures.
pub async fn read_chunk_markers(
    build_storage: &Storage,
    chunk_count: u32,
) -> Result<Vec<Option<ChunkMarker>>, IndexError> {
    futures::stream::iter((0..chunk_count).map(|chunk_index| async move {
        build_storage
            .get_json::<ChunkMarker>(&chunk_marker_key(chunk_index))
            .await
            .map_err(IndexError::from)
    }))
    .buffered(MARKER_READ_CONCURRENCY)
    .try_collect()
    .await
}

/// Finalizes the chunked build at `build_storage` into a complete index:
/// verify the chunk markers, ensure the merged frames table (reusing a
/// count-verified survivor, else rebuilding from the immutable chunk tables),
/// re-pool episodes, union episode metadata, build the ANN index and episode
/// ordering, re-verify the row count, and seal with the completeness
/// manifest. Publication (`active.json`) is the CALLER's separate step.
///
/// Idempotent and convergent: a complete manifest short-circuits; every step
/// either reuses verified state or overwrites rederivable state, so any
/// number of sequential re-runs converge. Two CONCURRENT finalizes of one
/// build dir can duplicate merged rows mid-flight; the pre-seal recount
/// refuses to seal that state.
///
/// # Errors
///
/// Returns [`IndexError::InvalidConfig`] for a missing/inconsistent plan or
/// marker set, [`IndexError::MergedFrameCountMismatch`] when the merged table
/// cannot be made to match the markers, and storage/lance/arrow variants on
/// step failures.
#[allow(clippy::too_many_lines)]
pub async fn finalize_build(build_storage: &Storage) -> Result<IndexReport, IndexError> {
    let started_at = std::time::Instant::now();

    // Idempotent re-delivery: an already-complete build needs no rework.
    if let Some(existing) = build_storage
        .get_json::<IndexManifest>(MANIFEST_FILE_NAME)
        .await?
        && existing.is_complete()
    {
        tracing::info!(
            build = build_storage.describe(),
            "finalize found an already-complete index; nothing to do"
        );
        return Ok(IndexReport {
            episodes: existing.total_episodes,
            episodes_quarantined: 0,
            frames_indexed: existing.total_frames_indexed,
            previews_written: 0,
            elapsed_secs: started_at.elapsed().as_secs_f64(),
        });
    }

    let plan = read_build_plan(build_storage).await?;
    let markers = read_chunk_markers(build_storage, plan.chunk_count).await?;
    let verified = verify_chunk_markers(&plan, &markers)?;
    tracing::info!(
        chunk_count = plan.chunk_count,
        total_episodes = verified.total_episodes,
        total_frames_expected = verified.total_frames_expected,
        total_episodes_quarantined = verified.total_episodes_quarantined,
        "finalize verified the chunk set"
    );

    let connection = with_step_timeout(
        "connect_lance_merged",
        || "connect to the build's lance database".to_owned(),
        connect_lance(build_storage),
    )
    .await?;
    let embedding_dimension =
        i32::try_from(plan.manifest_template.embedding_dimension).map_err(|_| {
            IndexError::InvalidConfig {
                detail: format!(
                    "embedding dimension {} exceeds i32 range",
                    plan.manifest_template.embedding_dimension
                ),
            }
        })?;

    let merged_frames =
        ensure_merged_frames(build_storage, &connection, embedding_dimension, &verified).await?;

    // Re-pool episodes from the merged frames (overwrite-of-rederivable; the
    // single pooling path — never a union of per-chunk pooled rows).
    with_step_deadline(
        "materialize_episodes",
        || "re-pool the episodes table from the merged frames".to_owned(),
        LONG_STEP_DEADLINE,
        crate::episodes::materialize_episodes_table(
            &connection,
            &merged_frames,
            plan.manifest_template.embedding_dimension,
        ),
    )
    .await?;

    merge_chunk_episode_metadata(build_storage, &connection, &verified).await?;

    // An interim (incomplete) manifest so `OpenedIndex::open` can run the
    // episode-ordering step over this build.
    let interim_manifest = merged_manifest_from_template(
        &plan.manifest_template,
        verified.total_episodes,
        verified.total_frames_expected,
        pareto_index_core::IndexPublicationState::Checkpoint {
            target_total_episodes: verified.total_episodes,
        },
    );
    with_step_timeout(
        "write_interim_manifest",
        || "write the interim manifest".to_owned(),
        async {
            build_storage
                .put_json_atomically(MANIFEST_FILE_NAME, &interim_manifest)
                .await?;
            Ok(())
        },
    )
    .await?;

    let vector_index_status = with_step_deadline(
        "build_vector_index",
        || "build the frames-table ANN vector index".to_owned(),
        LONG_STEP_DEADLINE,
        pareto_index_core::build_index(&merged_frames),
    )
    .await?;
    tracing::info!(?vector_index_status, "finalized frames-table vector index");

    let opened = OpenedIndex::open(build_storage.clone()).await?;
    let ordering_status = with_step_deadline(
        "build_episode_ordering",
        || "build the episode ordering".to_owned(),
        LONG_STEP_DEADLINE,
        crate::ordering::build_episode_ordering(&opened),
    )
    .await?;
    tracing::info!(?ordering_status, "finalized episode ordering");

    // Re-verify IMMEDIATELY before the seal: rows a concurrent writer landed
    // after the merge's own verification must fail here, never publish.
    let sealed_row_count = count_merged_frames(&merged_frames).await?;
    if sealed_row_count != verified.total_frames_expected {
        return Err(IndexError::MergedFrameCountMismatch {
            expected: verified.total_frames_expected,
            actual: sealed_row_count,
        });
    }

    let complete_manifest = merged_manifest_from_template(
        &plan.manifest_template,
        verified.total_episodes,
        verified.total_frames_expected,
        pareto_index_core::IndexPublicationState::Complete,
    );
    with_step_timeout(
        "write_complete_manifest",
        || "write the completeness manifest".to_owned(),
        async {
            build_storage
                .put_json_atomically(MANIFEST_FILE_NAME, &complete_manifest)
                .await?;
            Ok(())
        },
    )
    .await?;

    tracing::info!(
        build = build_storage.describe(),
        total_episodes = verified.total_episodes,
        total_frames_indexed = verified.total_frames_expected,
        "finalize produced a complete index"
    );
    Ok(IndexReport {
        episodes: verified.total_episodes,
        episodes_quarantined: verified.total_episodes_quarantined,
        frames_indexed: verified.total_frames_expected,
        previews_written: 0,
        elapsed_secs: started_at.elapsed().as_secs_f64(),
    })
}

/// Ensures the merged frames table matches the verified chunk totals:
/// an existing table with exactly the expected row count is reused (rows only
/// ever arrive from the immutable chunk tables, so the count is the identity);
/// anything else is rebuilt from scratch with `CreateTableMode::Overwrite`.
async fn ensure_merged_frames(
    build_storage: &Storage,
    connection: &lancedb::Connection,
    embedding_dimension: i32,
    verified: &VerifiedChunkSet,
) -> Result<lancedb::Table, IndexError> {
    match connection.open_table(FRAMES_TABLE).execute().await {
        Ok(existing) => {
            let existing_rows = count_merged_frames(&existing).await?;
            if existing_rows == verified.total_frames_expected {
                tracing::info!(
                    existing_rows,
                    "merged frames table already matches the chunk markers; reusing it"
                );
                return Ok(existing);
            }
            tracing::warn!(
                existing_rows,
                expected_rows = verified.total_frames_expected,
                "existing merged frames table does not match the chunk markers; rebuilding"
            );
        }
        Err(lancedb::Error::TableNotFound { .. }) => {}
        Err(open_error) => return Err(open_error.into()),
    }

    let merged_frames = with_step_timeout(
        "create_merged_frames_table",
        || "create the empty merged frames table".to_owned(),
        async {
            Ok(connection
                .create_empty_table(FRAMES_TABLE, frames_table_schema(embedding_dimension))
                .mode(lancedb::database::CreateTableMode::Overwrite)
                .execute()
                .await?)
        },
    )
    .await?;
    for attempt_prefix in &verified.attempt_prefixes_in_chunk_order {
        append_chunk_frames(build_storage, attempt_prefix, &merged_frames).await?;
    }

    let merged_rows = count_merged_frames(&merged_frames).await?;
    if merged_rows != verified.total_frames_expected {
        return Err(IndexError::MergedFrameCountMismatch {
            expected: verified.total_frames_expected,
            actual: merged_rows,
        });
    }
    Ok(merged_frames)
}

async fn count_merged_frames(merged_frames: &lancedb::Table) -> Result<u64, IndexError> {
    with_step_timeout(
        "count_merged_frames",
        || "count rows of the merged frames table".to_owned(),
        async { Ok(merged_frames.count_rows(None).await?) },
    )
    .await
    .map(|rows| u64::try_from(rows).unwrap_or(u64::MAX))
}

/// Streams one chunk's `frames.lance` rows into the merged frames table in
/// bounded commits, never holding a whole chunk's vectors in memory.
async fn append_chunk_frames(
    build_storage: &Storage,
    attempt_prefix: &str,
    merged_frames: &lancedb::Table,
) -> Result<(), IndexError> {
    let chunk_connection = with_step_timeout(
        "connect_lance_chunk",
        || format!("connect to chunk attempt {attempt_prefix:?}"),
        connect_lance(&build_storage.child(attempt_prefix)),
    )
    .await?;
    let chunk_frames = chunk_connection.open_table(FRAMES_TABLE).execute().await?;
    let mut frame_batches = chunk_frames.query().execute().await?;
    let mut buffered: Vec<arrow_array::RecordBatch> = Vec::new();
    let mut buffered_rows: usize = 0;
    let mut appended_rows: u64 = 0;
    while let Some(batch) = frame_batches.try_next().await? {
        buffered_rows += batch.num_rows();
        buffered.push(batch);
        if buffered_rows >= FRAME_APPEND_ROWS {
            flush_frame_batches(merged_frames, std::mem::take(&mut buffered)).await?;
            appended_rows += buffered_rows as u64;
            buffered_rows = 0;
        }
    }
    appended_rows += buffered_rows as u64;
    flush_frame_batches(merged_frames, buffered).await?;
    tracing::info!(attempt_prefix, appended_rows, "appended chunk frames");
    Ok(())
}

/// Commits one buffered group of frame batches (no-op for an empty group).
async fn flush_frame_batches(
    merged_frames: &lancedb::Table,
    batches: Vec<arrow_array::RecordBatch>,
) -> Result<(), IndexError> {
    if batches.is_empty() {
        return Ok(());
    }
    let batch_rows: usize = batches.iter().map(arrow_array::RecordBatch::num_rows).sum();
    with_step_timeout(
        "merged_frames_append",
        || format!("{batch_rows}-row merged frames.lance append"),
        async {
            merged_frames.add(batches).execute().await?;
            Ok(())
        },
    )
    .await
}

/// Loads and concatenates every chunk's episode-metadata rows (disjoint
/// episodes) and overwrites the merged metadata table.
async fn merge_chunk_episode_metadata(
    build_storage: &Storage,
    connection: &lancedb::Connection,
    verified: &VerifiedChunkSet,
) -> Result<(), IndexError> {
    let mut dataset_fps: Option<f64> = None;
    let mut episodes = Vec::new();
    for attempt_prefix in &verified.attempt_prefixes_in_chunk_order {
        let chunk_connection = with_step_timeout(
            "connect_lance_chunk_metadata",
            || format!("connect to chunk attempt {attempt_prefix:?} for episode metadata"),
            connect_lance(&build_storage.child(attempt_prefix)),
        )
        .await?;
        let Some(chunk_metadata) =
            episode_metadata_table::load_episode_metadata_table(&chunk_connection).await?
        else {
            return Err(IndexError::InvalidConfig {
                detail: format!("chunk attempt {attempt_prefix:?} has no episode-metadata table"),
            });
        };
        dataset_fps.get_or_insert(chunk_metadata.fps);
        episodes.extend(chunk_metadata.episodes);
    }
    episodes.sort_unstable_by_key(|episode| episode.episode_index);
    let combined = IndexEpisodeMeta {
        fps: dataset_fps.unwrap_or_default(),
        episodes,
    };

    let metadata_batch = episode_metadata_table::episode_metadata_record_batch(&combined)?;
    let metadata_table = with_step_deadline(
        "merge_episode_metadata",
        || "overwrite the merged episode-metadata table".to_owned(),
        LONG_STEP_DEADLINE,
        async {
            Ok(connection
                .create_table(
                    episode_metadata_table::EPISODE_METADATA_TABLE,
                    vec![metadata_batch],
                )
                .mode(lancedb::database::CreateTableMode::Overwrite)
                .execute()
                .await?)
        },
    )
    .await?;
    metadata_table
        .create_index(
            &["key"],
            lancedb::index::Index::BTree(lancedb::index::scalar::BTreeIndexBuilder::default()),
        )
        .execute()
        .await?;
    episode_metadata_table::synchronize_episode_metadata_revision(connection, build_storage)
        .await?;
    Ok(())
}

#[cfg(test)]
// Small fixture values cast freely; none approach any lossy boundary.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
mod tests {
    use wiremock::matchers::method;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;

    fn plan_with_chunks(chunk_count: u32) -> BuildPlan {
        BuildPlan {
            version: BUILD_PLAN_VERSION,
            chunk_count,
            manifest_template: IndexManifest {
                version: crate::manifest::SUPPORTED_MANIFEST_VERSION,
                dataset_root: std::path::PathBuf::from("/datasets/example"),
                embedding_model_id: "mock/deterministic-v1".to_owned(),
                embedding_dimension: 1408,
                sample_fps: 1.0,
                frame_max_dim: 512,
                preview_height: 360,
                cameras_indexed: vec!["observation.images.up".to_owned()],
                total_episodes: 0,
                total_frames_indexed: 0,
                created_at_unix_secs: 0,
                publication_state: pareto_index_core::IndexPublicationState::Checkpoint {
                    target_total_episodes: 0,
                },
            },
            selected_episode_indices: Vec::new(),
            ingest_identity: None,
        }
    }

    #[test]
    fn legacy_plan_json_without_staged_fields_still_parses() {
        // Persisted plans from before staged ingestion predate these fields;
        // serde defaults must keep them readable forever.
        let legacy_plan_json = serde_json::to_value(plan_with_chunks(2)).map(|mut value| {
            let plan_object = value.as_object_mut().expect("plan serializes to an object");
            plan_object.remove("selected_episode_indices");
            plan_object.remove("ingest_identity");
            value
        });
        let parsed: BuildPlan = serde_json::from_value(legacy_plan_json.expect("serialize plan"))
            .expect("legacy plan parses");
        assert_eq!(parsed.chunk_count, 2);
        assert!(parsed.selected_episode_indices.is_empty());
        assert!(parsed.ingest_identity.is_none());
    }

    fn marker(chunk_index: u32, chunk_count: u32, episodes: u32, frames: u64) -> ChunkMarker {
        ChunkMarker {
            version: CHUNK_MARKER_VERSION,
            chunk_index,
            chunk_count,
            attempt_prefix: chunk_attempt_prefix(chunk_index, "attempt-a"),
            episodes,
            frames_indexed: frames,
            episodes_quarantined: 0,
        }
    }

    #[test]
    fn a_complete_marker_set_verifies_with_summed_totals_in_chunk_order() {
        let plan = plan_with_chunks(3);
        let markers = vec![
            Some(marker(0, 3, 100, 7_000)),
            Some(marker(1, 3, 100, 7_100)),
            Some(marker(2, 3, 46, 3_200)),
        ];

        let verified = verify_chunk_markers(&plan, &markers).expect("complete set verifies");

        assert_eq!(verified.total_episodes, 246);
        assert_eq!(verified.total_frames_expected, 17_300);
        assert_eq!(
            verified.attempt_prefixes_in_chunk_order,
            vec![
                "chunks/00000/attempt-a",
                "chunks/00001/attempt-a",
                "chunks/00002/attempt-a"
            ]
        );
    }

    #[test]
    fn a_missing_marker_names_its_exact_key() {
        let plan = plan_with_chunks(2);
        let markers = vec![Some(marker(0, 2, 10, 700)), None];

        let error = verify_chunk_markers(&plan, &markers).expect_err("incomplete set fails");

        assert!(
            error.to_string().contains("markers/chunks/00001.json"),
            "error should name the missing marker key: {error}"
        );
    }

    #[test]
    fn a_marker_from_a_different_split_is_rejected() {
        let plan = plan_with_chunks(2);
        let markers = vec![Some(marker(0, 2, 10, 700)), Some(marker(1, 3, 10, 700))];

        verify_chunk_markers(&plan, &markers).expect_err("mismatched chunk_count fails");
    }

    #[test]
    fn a_quarantine_total_over_budget_refuses_to_verify() {
        let plan = plan_with_chunks(1);
        let mut over_budget = marker(0, 1, 100, 7_000);
        // Budget for 109 planned episodes is max(109/100, 8) = 8; nine is over.
        over_budget.episodes_quarantined = 9;
        let markers = vec![Some(over_budget)];

        let error = verify_chunk_markers(&plan, &markers).expect_err("over budget fails");
        assert!(
            error.to_string().contains("quarantined"),
            "error should explain the quarantine budget: {error}"
        );
    }

    #[test]
    fn marker_keys_are_zero_padded_and_stable() {
        assert_eq!(chunk_marker_key(0), "markers/chunks/00000.json");
        assert_eq!(chunk_marker_key(12), "markers/chunks/00012.json");
        assert_eq!(
            chunk_attempt_prefix(3, "attempt-id"),
            "chunks/00003/attempt-id"
        );
    }

    #[tokio::test]
    async fn racing_chunk_attempts_elect_exactly_one_winning_marker() {
        let scratch_dir = tempfile::tempdir().expect("tempdir");
        let build_storage = Storage::open_local_for_tests(scratch_dir.path());

        // A zombie attempt and its redelivery race their FINAL write; the
        // create-if-absent marker elects exactly one winner and the loser's
        // attempt prefix stays unreferenced garbage.
        let zombie_attempt = ChunkMarker {
            attempt_prefix: chunk_attempt_prefix(0, "run-a1"),
            ..marker(0, 1, 5, 100)
        };
        let redelivered_attempt = ChunkMarker {
            attempt_prefix: chunk_attempt_prefix(0, "run-a2"),
            ..marker(0, 1, 5, 100)
        };
        let (zombie_outcome, redelivered_outcome) = tokio::join!(
            write_chunk_marker(&build_storage, &zombie_attempt),
            write_chunk_marker(&build_storage, &redelivered_attempt),
        );
        let outcomes = [
            zombie_outcome.expect("zombie write completes"),
            redelivered_outcome.expect("redelivered write completes"),
        ];
        assert_eq!(
            outcomes
                .iter()
                .filter(|outcome| **outcome == pareto_storage::PutOutcome::Created)
                .count(),
            1,
            "exactly one attempt wins the marker: {outcomes:?}"
        );

        let winning_marker: ChunkMarker = build_storage
            .get_json(&chunk_marker_key(0))
            .await
            .expect("read the winner")
            .expect("a winner exists");
        assert!(
            winning_marker == zombie_attempt || winning_marker == redelivered_attempt,
            "the durable marker is one attempt verbatim, never a blend"
        );
    }

    fn chunk_frame_row(episode_index: u32, frame_index: i64) -> crate::build::FrameRow {
        crate::build::FrameRow {
            frame_id: format!("ep{episode_index:05}-up-{frame_index:05}"),
            episode_index: i64::from(episode_index),
            camera: "observation.images.up".to_owned(),
            t_sec: frame_index as f32,
            frame_index,
            task: "pick the brick".to_owned(),
            vector: vec![1.0, 0.0],
        }
    }

    fn chunk_episode_meta(episode_index: u32) -> pareto_index_core::EpisodeMeta {
        pareto_index_core::EpisodeMeta {
            episode_index,
            tasks: vec!["pick the brick".to_owned()],
            length_frames: 30,
            cameras: vec!["observation.images.up".to_owned()],
            depth_cameras: Vec::new(),
            preview_renditions: std::collections::BTreeMap::new(),
            representative_preview_frames: Vec::new(),
        }
    }

    /// Writes one complete chunk (frames + episode-metadata lance tables at an
    /// attempt prefix, then the marker LAST) exactly like a chunk builder
    /// would, and returns its marker.
    async fn write_complete_chunk(
        build_storage: &Storage,
        chunk_index: u32,
        chunk_count: u32,
        episode_indices: &[u32],
        frames_per_episode: i64,
    ) -> ChunkMarker {
        let attempt_prefix = chunk_attempt_prefix(chunk_index, "attempt-a");
        let chunk_connection = connect_lance(&build_storage.child(&attempt_prefix))
            .await
            .expect("connect chunk lance");
        let schema = frames_table_schema(2);
        let rows: Vec<crate::build::FrameRow> = episode_indices
            .iter()
            .flat_map(|episode_index| {
                (0..frames_per_episode)
                    .map(|frame_index| chunk_frame_row(*episode_index, frame_index))
            })
            .collect();
        let frames_indexed = rows.len() as u64;
        let frames_table = chunk_connection
            .create_empty_table(FRAMES_TABLE, schema.clone())
            .execute()
            .await
            .expect("create chunk frames table");
        frames_table
            .add(
                crate::build::frame_rows_to_record_batch(&schema, 2, rows)
                    .expect("chunk frame batch"),
            )
            .execute()
            .await
            .expect("seed chunk frames");

        let chunk_meta = IndexEpisodeMeta {
            fps: 30.0,
            episodes: episode_indices
                .iter()
                .map(|episode_index| chunk_episode_meta(*episode_index))
                .collect(),
        };
        let metadata_batch = episode_metadata_table::episode_metadata_record_batch(&chunk_meta)
            .expect("chunk metadata batch");
        chunk_connection
            .create_table(
                episode_metadata_table::EPISODE_METADATA_TABLE,
                vec![metadata_batch],
            )
            .execute()
            .await
            .expect("create chunk metadata table");

        let marker = ChunkMarker {
            version: CHUNK_MARKER_VERSION,
            chunk_index,
            chunk_count,
            attempt_prefix,
            episodes: episode_indices.len() as u32,
            frames_indexed,
            episodes_quarantined: 0,
        };
        write_chunk_marker(build_storage, &marker)
            .await
            .expect("write chunk marker");
        marker
    }

    fn local_test_plan(chunk_count: u32) -> BuildPlan {
        let mut plan = plan_with_chunks(chunk_count);
        plan.manifest_template.embedding_dimension = 2;
        plan
    }

    /// Serves valid clustering responses the way the gpu-decode sidecar
    /// would, so finalize's episode-ordering step can run against local
    /// storage. The returned server's `uri()` goes into `PARETO_CLUSTER_URL`.
    async fn spawn_fake_cluster_service(episode_indices: Vec<i64>) -> MockServer {
        // Two clusters plus one noise episode: a non-degenerate ordering the
        // client-side sidecar validation accepts.
        let episodes: Vec<crate::ordering::EpisodeOrder> = episode_indices
            .iter()
            .enumerate()
            .map(|(order, episode_index)| crate::ordering::EpisodeOrder {
                episode_index: *episode_index,
                order_index: order as u32,
                mean_knn_distance: 0.1 + order as f32 * 0.1,
                cluster_id: Some(match order {
                    0 | 1 => 1,
                    _ if order + 1 == episode_indices.len() => -1,
                    _ => 2,
                }),
                dist_to_midpoint: Some(0.01),
            })
            .collect();
        let noise_count = 1_usize;
        let sidecar = crate::ordering::OrderingSidecar {
            method: crate::ordering::OrderingMethod::HdbscanV1,
            k_neighbors: u32::try_from(crate::ordering::ORDERING_K_NEIGHBORS)
                .expect("small constant"),
            episode_count: episode_indices.len() as u32,
            cluster_histogram: Some(vec![
                2,
                u32::try_from(episode_indices.len() - 2 - noise_count).expect("small test set"),
            ]),
            noise_fraction: Some(noise_count as f32 / episode_indices.len() as f32),
            episodes,
        };
        let mock_server = MockServer::start().await;
        // The production client owns the endpoint path, so the fake, like its
        // raw-TCP predecessor, answers any POST.
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&sidecar))
            .mount(&mock_server)
            .await;
        mock_server
    }

    /// A cluster service that reports the dataset as unclusterable, the way
    /// gpu-decode does when every HDBSCAN attempt is invalid or degenerate.
    async fn spawn_degenerate_cluster_service() -> MockServer {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(422).set_body_raw(
                r#"{"detail":"all HDBSCAN attempts (eom, leaf, single-cluster) were invalid or degenerate"}"#,
                "application/json",
            ))
            .mount(&mock_server)
            .await;
        mock_server
    }

    /// Serializes finalize tests that route the ordering step through the
    /// process-global `PARETO_CLUSTER_URL` variable.
    static CLUSTER_URL_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    #[tokio::test]
    async fn finalize_build_merges_chunks_seals_and_is_idempotent() {
        let scratch_dir = tempfile::tempdir().expect("tempdir");
        let build_storage = Storage::open_local_for_tests(scratch_dir.path());

        freeze_build_plan(&build_storage, &local_test_plan(2))
            .await
            .expect("freeze plan");
        write_complete_chunk(&build_storage, 0, 2, &[0, 1], 3).await;
        write_complete_chunk(&build_storage, 1, 2, &[2, 3, 4], 3).await;

        let _cluster_url_guard = CLUSTER_URL_TEST_LOCK.lock().await;
        let cluster_service = spawn_fake_cluster_service(vec![0, 1, 2, 3, 4]).await;
        // SAFETY: process-global test configuration; this is the only lib test
        // exercising the ordering step, and it never asserts on the var's
        // absence elsewhere. Ordering tests serialize on CLUSTER_URL_TEST_LOCK.
        unsafe {
            std::env::set_var(
                crate::ordering::PARETO_CLUSTER_URL_ENV_VAR,
                cluster_service.uri(),
            );
        }

        let report = finalize_build(&build_storage).await.expect("finalize");
        assert_eq!(report.episodes, 5);
        assert_eq!(report.frames_indexed, 15);

        let manifest: IndexManifest = build_storage
            .get_json(MANIFEST_FILE_NAME)
            .await
            .expect("read manifest")
            .expect("manifest exists");
        assert!(
            manifest.is_complete(),
            "finalize must seal a complete manifest"
        );
        assert_eq!(manifest.total_episodes, 5);
        assert_eq!(manifest.total_frames_indexed, 15);

        // Re-delivery: an already-complete build is a fast no-op that still
        // reports the sealed totals.
        let rerun = finalize_build(&build_storage).await.expect("re-finalize");
        assert_eq!(rerun.episodes, 5);
        assert_eq!(rerun.frames_indexed, 15);
    }

    #[tokio::test]
    async fn finalize_build_fails_loud_when_clustering_is_degenerate() {
        let scratch_dir = tempfile::tempdir().expect("tempdir");
        let build_storage = Storage::open_local_for_tests(scratch_dir.path());

        freeze_build_plan(&build_storage, &local_test_plan(1))
            .await
            .expect("freeze plan");
        write_complete_chunk(&build_storage, 0, 1, &[0, 1], 3).await;

        let _cluster_url_guard = CLUSTER_URL_TEST_LOCK.lock().await;
        let cluster_service = spawn_degenerate_cluster_service().await;
        // SAFETY: see the sibling ordering test; serialized on the same lock.
        unsafe {
            std::env::set_var(
                crate::ordering::PARETO_CLUSTER_URL_ENV_VAR,
                cluster_service.uri(),
            );
        }

        // Clustering is a REQUIRED product feature: a dataset the service
        // cannot cluster must never seal a complete manifest. (The service
        // itself only reports degenerate when even the per-task noise-bucket
        // fallback found no clusters anywhere.)
        let error = finalize_build(&build_storage)
            .await
            .expect_err("degenerate clustering must block the seal");
        assert!(
            matches!(error, IndexError::Clustering { .. }),
            "expected a clustering error, got {error:?}"
        );

        let manifest: Option<IndexManifest> = build_storage
            .get_json(MANIFEST_FILE_NAME)
            .await
            .expect("read manifest");
        assert!(
            manifest.is_none_or(|manifest| !manifest.is_complete()),
            "no complete manifest may exist after a clustering failure"
        );
        assert!(
            build_storage
                .get_bytes(pareto_index_core::paths::EPISODE_ORDERING_FILE_NAME)
                .await
                .expect("probe ordering sidecar")
                .is_none(),
            "no ordering sidecar may be written for a degenerate clustering"
        );
    }

    #[tokio::test]
    async fn finalize_build_refuses_to_seal_a_count_mismatch() {
        let scratch_dir = tempfile::tempdir().expect("tempdir");
        let build_storage = Storage::open_local_for_tests(scratch_dir.path());

        freeze_build_plan(&build_storage, &local_test_plan(1))
            .await
            .expect("freeze plan");
        let honest = write_complete_chunk(&build_storage, 0, 1, &[0, 1], 3).await;

        // A marker overstating its frame count models rows that never landed
        // (or a zombie's rows the successor cannot account for): the rebuild
        // from immutable chunk tables cannot reach the claimed sum, so
        // finalize must refuse rather than publish silently-wrong totals.
        let overstated = ChunkMarker {
            frames_indexed: honest.frames_indexed + 1,
            ..honest
        };
        build_storage
            .delete(&chunk_marker_key(0))
            .await
            .expect("drop honest marker");
        write_chunk_marker(&build_storage, &overstated)
            .await
            .expect("write overstated marker");

        let error = finalize_build(&build_storage)
            .await
            .expect_err("mismatch must fail");
        assert!(
            matches!(
                error,
                IndexError::MergedFrameCountMismatch {
                    expected: 7,
                    actual: 6
                }
            ),
            "expected MergedFrameCountMismatch, got {error:?}"
        );
    }
}
