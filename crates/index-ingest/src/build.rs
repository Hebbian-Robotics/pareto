use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use arrow_array::types::Float32Type;
use arrow_array::{FixedSizeListArray, Float32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use futures::{StreamExt, TryStreamExt};
use pareto_embed::{EmbedError, EmbeddingProvider};
use pareto_lerobot::{Dataset, Episode};
use pareto_storage::Storage;
use tokio::sync::{Mutex as TokioMutex, Semaphore, mpsc};

use crate::FRAMES_TABLE;
use crate::config::{IndexConfig, ValidatedIndexConfig};
use crate::episode_meta::{
    EpisodeMeta, IndexEpisodeMeta, PreviewCodec, PreviewRendition, RepresentativePreviewFrame,
};
use crate::error::IndexError;
use crate::gpu_decode::{GpuDecodeClient, GpuDecodeConfig};
use crate::manifest::{
    IndexManifest, IndexPublicationState, MANIFEST_FILE_NAME, SUPPORTED_MANIFEST_VERSION,
};
use crate::opened::connect_lance;
use crate::paths;
use crate::progress::IndexProgress;
use crate::sample::{EpisodeSampleSpec, SampleCandidate, select_sampled_episode_indices};
use pareto_index_core::l2_normalize;

use crate::step_limits::{step_timeout, with_step_deadline, with_step_timeout};

/// Rows are appended to the `LanceDB` table in chunks of roughly this size.
const ROWS_PER_LANCE_APPEND: usize = 2_048;

/// Distinct object-store video files fetched concurrently. Video objects are
/// hundreds of MB, so this remains below the much larger pair concurrency while
/// still filling the network and disk. Same-file callers are single-flighted
/// separately and therefore consume only one permit.
const MAX_CONCURRENT_SEGMENT_DOWNLOADS: usize = 8;

/// Neutral timeline frames denormalized into each episode metadata record.
const REPRESENTATIVE_PREVIEW_FRAME_COUNT: usize = 5;

/// Summary of a completed [`build_index`] run.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct IndexReport {
    /// Episodes indexed.
    pub episodes: u32,
    /// Episodes quarantined across ALL attempts of this build (excluded from
    /// the index; details in `quarantine.json` next to the build).
    pub episodes_quarantined: u32,
    /// Frame rows written to the `LanceDB` table (== thumbnails written).
    pub frames_indexed: u64,
    /// Preview clips written (one per indexed (episode, camera) pair).
    pub previews_written: u64,
    /// Wall-clock build duration in seconds.
    pub elapsed_secs: f64,
}

/// Builds a complete index onto `storage` (rooted at the index location) —
/// a DIRECT build: one staged build whose directory the caller chose.
///
/// The body is a composition of the staged kernel: freeze the plan
/// (create-if-absent) at the caller's root, run [`embed_chunk`] over every
/// chunk of the frozen partition, then converge the global artifacts with
/// [`crate::finalize::finalize_build`]. Chunks that already carry a winning
/// marker no-op, so re-running an interrupted build resumes at chunk grain
/// with no bespoke resume machinery. Frame decode REQUIRES the GPU decode
/// sidecar, and the episode ordering step requires the cluster service —
/// exactly as the durable path does, because it IS the durable path.
///
/// # Errors
///
/// Returns [`IndexError::InvalidConfig`] / [`IndexError::UnknownCamera`] /
/// [`IndexError::EpisodeNotFound`] for a bad configuration,
/// [`IndexError::AlreadyExists`] when `storage` already holds a complete
/// index and `config.overwrite` is `false`, and propagates
/// media/embed/lance/storage failures from the chunk and finalize steps.
pub async fn build_index(
    dataset: &Dataset,
    provider: Arc<dyn EmbeddingProvider>,
    storage: &Storage,
    config: &crate::config::ValidatedIndexConfig,
    progress: &(dyn Fn(IndexProgress) + Send + Sync),
) -> Result<IndexReport, IndexError> {
    let build_started_at = Instant::now();
    let cameras = resolve_cameras(dataset, config.cameras.as_deref())?;
    let selected_episodes = resolve_episodes(dataset, config.episodes.as_deref())?;
    let sampled_episodes = apply_episode_sample(selected_episodes, config.episode_sample);
    let selected_episode_indices: Vec<u32> = sampled_episodes
        .iter()
        .map(|episode| episode.episode_index)
        .collect();
    if selected_episode_indices.is_empty() {
        return Err(IndexError::InvalidConfig {
            detail: "the episode selection is empty; nothing to index".to_owned(),
        });
    }
    let total_episodes =
        u32::try_from(selected_episode_indices.len()).map_err(|_| IndexError::InvalidConfig {
            detail: "episode count exceeds u32 range".to_owned(),
        })?;

    // Overwrite cleanup deletes one object per frame-row fragment/thumbnail,
    // so a large abandoned build legitimately takes many minutes — wide
    // deadline; the per-delete calls stay bounded by the storage client.
    with_step_deadline(
        "prepare_index_storage",
        || "prepare index storage (overwrite cleanup + layout checks)".to_owned(),
        step_timeout() * 20,
        prepare_index_storage(storage, config),
    )
    .await?;

    let manifest_template = assemble_manifest(
        config,
        dataset,
        provider.model_id().to_owned(),
        provider.dimension(),
        cameras,
        total_episodes,
        0,
        IndexPublicationState::Checkpoint {
            target_total_episodes: total_episodes,
        },
    );
    let fresh_chunks = crate::staged::partition_episode_chunks(
        u64::from(total_episodes),
        crate::staged::DEFAULT_TARGET_CHUNK_EPISODES,
    );
    let plan = crate::finalize::BuildPlan {
        version: crate::finalize::BUILD_PLAN_VERSION,
        chunk_count: u32::try_from(fresh_chunks.len()).unwrap_or(u32::MAX),
        manifest_template,
        selected_episode_indices,
        // Direct builds are addressed by the caller's directory, not by a
        // content hash, so they carry no identity.
        ingest_identity: None,
    };
    let frozen = crate::finalize::freeze_build_plan(storage, &plan).await?;
    let frozen_selection_len =
        u64::try_from(frozen.selected_episode_indices.len()).expect("selection length fits in u64");
    let chunks =
        crate::staged::chunk_ranges_for_chunk_count(frozen_selection_len, frozen.chunk_count);

    // One attempt id per invocation: already-complete chunks short-circuit
    // on their marker, so a re-run resumes; a concurrent duplicate run
    // strands loser attempts as unreferenced garbage, never corruption.
    let attempt_id = format!(
        "direct-{}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
    );
    for chunk in chunks {
        embed_chunk(
            dataset,
            Arc::clone(&provider),
            storage,
            config,
            EmbedChunkRequest {
                chunk,
                attempt_id: attempt_id.clone(),
            },
            progress,
        )
        .await?;
    }

    let report = crate::finalize::finalize_build(storage).await?;
    progress(IndexProgress::Finished {
        frames_indexed: report.frames_indexed,
    });
    Ok(IndexReport {
        episodes: report.episodes,
        episodes_quarantined: report.episodes_quarantined,
        frames_indexed: report.frames_indexed,
        // Preview objects live at their final keys on storage; the pooled
        // count is not tracked across chunks.
        previews_written: 0,
        elapsed_secs: build_started_at.elapsed().as_secs_f64(),
    })
}

/// One staged chunk attempt, all inputs explicit data.
#[derive(Debug, Clone)]
pub struct EmbedChunkRequest {
    /// The chunk's frozen position range over the plan's selected episodes.
    pub chunk: crate::staged::EpisodeChunk,
    /// Unique id of THIS attempt; names the attempt-scoped lance prefix.
    /// Losing/zombie attempts leave unreferenced garbage under their own
    /// prefixes and never corrupt the winner.
    pub attempt_id: String,
}

/// Builds ONE chunk of a staged index build.
///
/// Embeds the chunk's contiguous episode range into an attempt-scoped lance
/// database (`chunks/{i}/{attempt}/frames.lance` + `episode_metadata.lance`),
/// writes thumbnails/previews/series at their episode-scoped FINAL keys in
/// the shared build dir (disjoint across chunks), and writes the chunk
/// marker LAST via create-if-absent. Idempotent: an existing marker (an
/// earlier winning attempt) short-circuits before any work, and a lost
/// marker race returns the winner's marker.
///
/// Deliberately absent from the chunk (finalize owns them): the pooled
/// episodes table, ANN index, episode ordering, quarantine log, and
/// manifest. The local quarantine budget is the WHOLE selection's budget —
/// [`crate::finalize::verify_chunk_markers`] is the central gate, so a
/// chunk whose local share exceeds a per-chunk pro-rata must not die here.
///
/// # Errors
///
/// Returns [`IndexError::InvalidConfig`] when the plan carries no frozen
/// selection or disagrees with the dataset/provider, and propagates
/// embed/decode/storage failures (episode-scoped ones quarantine instead).
#[allow(clippy::too_many_lines)]
pub async fn embed_chunk(
    dataset: &Dataset,
    provider: Arc<dyn EmbeddingProvider>,
    build_storage: &Storage,
    config: &crate::config::ValidatedIndexConfig,
    request: EmbedChunkRequest,
    progress: &(dyn Fn(IndexProgress) + Send + Sync),
) -> Result<crate::finalize::ChunkMarker, IndexError> {
    let chunk_index = request.chunk.chunk_index;
    if let Some(winning_marker) = build_storage
        .get_json::<crate::finalize::ChunkMarker>(&crate::finalize::chunk_marker_key(chunk_index))
        .await?
    {
        tracing::info!(chunk_index, "chunk already has a winning marker; no-op");
        return Ok(winning_marker);
    }

    let plan = crate::finalize::read_build_plan(build_storage).await?;
    let chunk_episode_indices = chunk_episode_indices_from_plan(&plan, request.chunk)?;
    if provider.dimension() != plan.manifest_template.embedding_dimension {
        return Err(IndexError::InvalidConfig {
            detail: format!(
                "embedding provider dimension {} disagrees with the frozen plan's {}",
                provider.dimension(),
                plan.manifest_template.embedding_dimension
            ),
        });
    }

    let episodes = resolve_episodes(dataset, Some(chunk_episode_indices))?;
    let cameras = resolve_cameras(
        dataset,
        Some(plan.manifest_template.cameras_indexed.as_slice()),
    )?;
    let gpu_decode_client = initialize_gpu_decode_client(config.gpu_decode.as_ref()).await?;

    let embedding_dimension =
        i32::try_from(provider.dimension()).map_err(|_| IndexError::InvalidConfig {
            detail: format!(
                "embedding dimension {} exceeds i32 range",
                provider.dimension()
            ),
        })?;
    let schema = frames_table_schema(embedding_dimension);
    // Frames and episode metadata land in the attempt-scoped prefix; assets
    // and series go through `build_storage` to their final episode-scoped
    // keys. This split is the whole concurrency story: chunk tables never
    // collide, and the shared-key artifacts are disjoint by episode.
    let attempt_storage = build_storage.child(&crate::finalize::chunk_attempt_prefix(
        chunk_index,
        &request.attempt_id,
    ));
    let connection = with_step_timeout(
        "connect_lance",
        || "connect to the chunk attempt's lance database".to_owned(),
        connect_lance(&attempt_storage),
    )
    .await?;
    let table = connection
        .create_empty_table(FRAMES_TABLE, schema.clone())
        .execute()
        .await?;

    let frames_total_estimate = estimate_total_frames(&episodes, &cameras, config.sample_fps)?;
    let chunk_episode_total =
        u32::try_from(episodes.len()).map_err(|_| IndexError::InvalidConfig {
            detail: "episode count exceeds u32 range".to_owned(),
        })?;
    progress(IndexProgress::Started {
        total_episodes: chunk_episode_total,
        cameras: cameras.clone(),
    });

    let context = PairContext::for_config(
        dataset,
        build_storage,
        Arc::clone(&provider),
        gpu_decode_client,
        config,
        progress,
    );
    let whole_selection_quarantine_budget = crate::quarantine::quarantine_budget(
        u32::try_from(plan.selected_episode_indices.len()).unwrap_or(u32::MAX),
    );
    let (episodes_outcome, chunk_frames_written, quarantined_this_chunk) =
        index_all_episode_cameras(
            &context,
            &table,
            &schema,
            embedding_dimension,
            frames_total_estimate,
            &episodes,
            &cameras,
            config,
            whole_selection_quarantine_budget,
        )
        .await?;

    let quarantined_now: BTreeSet<u32> = quarantined_this_chunk
        .iter()
        .map(|quarantined| quarantined.episode_index)
        .collect();
    let surviving_episodes: Vec<&Episode> = episodes
        .iter()
        .copied()
        .filter(|episode| !quarantined_now.contains(&episode.episode_index))
        .collect();
    write_chunk_derived_artifacts(
        &connection,
        &table,
        &attempt_storage,
        build_storage,
        dataset,
        &surviving_episodes,
        &cameras,
        &episodes_outcome,
        chunk_index,
    )
    .await?;

    let marker = crate::finalize::ChunkMarker {
        version: crate::finalize::CHUNK_MARKER_VERSION,
        chunk_index,
        chunk_count: plan.chunk_count,
        attempt_prefix: crate::finalize::chunk_attempt_prefix(chunk_index, &request.attempt_id),
        episodes: u32::try_from(surviving_episodes.len()).unwrap_or(u32::MAX),
        frames_indexed: chunk_frames_written,
        episodes_quarantined: u32::try_from(quarantined_this_chunk.len()).unwrap_or(u32::MAX),
    };
    progress(IndexProgress::Finished {
        frames_indexed: chunk_frames_written,
    });
    write_or_adopt_chunk_marker(build_storage, marker).await
}

/// The chunk's derived artifacts after its pairs complete: the episode
/// metadata slice (attempt-scoped, merged centrally by finalize) and the
/// viewer series at their shared final keys.
#[allow(clippy::too_many_arguments)]
async fn write_chunk_derived_artifacts(
    connection: &lancedb::Connection,
    table: &lancedb::Table,
    attempt_storage: &Storage,
    build_storage: &Storage,
    dataset: &Dataset,
    surviving_episodes: &[&Episode],
    cameras: &[String],
    episodes_outcome: &EpisodesBuildOutcome,
    chunk_index: u32,
) -> Result<(), IndexError> {
    let representative_preview_frames_by_episode =
        materialize_representative_preview_frames(table, surviving_episodes, cameras).await?;
    let episode_meta = build_episode_meta(
        surviving_episodes,
        cameras,
        &dataset.depth_video_keys(),
        dataset.fps(),
        &episodes_outcome.renditions_by_episode,
        &representative_preview_frames_by_episode,
    );
    replace_episode_metadata_table(connection, attempt_storage, &episode_meta).await?;

    let series_episode_indices: Vec<u32> = surviving_episodes
        .iter()
        .map(|episode| episode.episode_index)
        .collect();
    let series_written =
        crate::series::write_episode_series(build_storage, dataset, &series_episode_indices)
            .await?;
    tracing::debug!(
        series_written,
        chunk_index,
        "wrote the chunk's viewer series"
    );
    Ok(())
}

/// Validates one chunk against the frozen plan and returns its slice of the
/// plan's episode selection.
fn chunk_episode_indices_from_plan(
    plan: &crate::finalize::BuildPlan,
    chunk: crate::staged::EpisodeChunk,
) -> Result<&[u32], IndexError> {
    if chunk.chunk_index >= plan.chunk_count {
        return Err(IndexError::InvalidConfig {
            detail: format!(
                "chunk index {} out of range for a {}-chunk plan",
                chunk.chunk_index, plan.chunk_count
            ),
        });
    }
    if plan.selected_episode_indices.is_empty() {
        return Err(IndexError::InvalidConfig {
            detail: "build plan has no frozen episode selection; staged chunks require one"
                .to_owned(),
        });
    }
    let selection_len = plan.selected_episode_indices.len();
    let chunk_start = usize::try_from(chunk.start_position).unwrap_or(usize::MAX);
    let chunk_end = usize::try_from(chunk.end_position_exclusive).unwrap_or(usize::MAX);
    plan.selected_episode_indices
        .get(chunk_start..chunk_end)
        .ok_or_else(|| IndexError::InvalidConfig {
            detail: format!(
                "chunk range {chunk_start}..{chunk_end} exceeds the plan's \
                 {selection_len}-episode selection"
            ),
        })
}

/// Writes the chunk marker create-if-absent; on a lost race the concurrent
/// winner's marker is the truth and this attempt's prefix is unreferenced
/// garbage.
async fn write_or_adopt_chunk_marker(
    build_storage: &Storage,
    marker: crate::finalize::ChunkMarker,
) -> Result<crate::finalize::ChunkMarker, IndexError> {
    let chunk_index = marker.chunk_index;
    match crate::finalize::write_chunk_marker(build_storage, &marker).await? {
        pareto_storage::PutOutcome::Created => Ok(marker),
        pareto_storage::PutOutcome::AlreadyExists => {
            let winning_marker = build_storage
                .get_json::<crate::finalize::ChunkMarker>(&crate::finalize::chunk_marker_key(
                    chunk_index,
                ))
                .await?
                .ok_or_else(|| IndexError::InvalidConfig {
                    detail: format!("chunk {chunk_index} marker vanished after a lost create race"),
                })?;
            tracing::info!(chunk_index, "lost the marker race; returning the winner");
            Ok(winning_marker)
        }
    }
}

/// The identity facts only the caller (catalog + embedder deployment) knows;
/// everything else the plan step derives from the dataset and index config.
#[derive(Debug, Clone)]
pub struct PlanIngestBuildRequest {
    /// The catalog dataset id the build serves.
    pub dataset_id: String,
    /// Immutable fingerprint of the source: the upstream revision for
    /// acquired datasets, or the dataset root URI for path-registered ones.
    pub source_fingerprint: String,
    /// Embedding model the chunks will run, frozen into plan and identity.
    pub embed_model_id: String,
    /// Embedding vector dimensionality of that model.
    pub embed_dimensions: u32,
    /// Stamped at admission when `overwrite=true`: forces a fresh directory
    /// for an intentional rebuild of an unchanged spec.
    pub rebuild_salt: Option<String>,
    /// Episodes per chunk the partition aims for.
    pub target_chunk_episodes: u64,
}

/// The frozen plan's summary the staged workflow drives its chunks from.
/// Small by construction: the full plan (with the entire episode selection)
/// lives in the build directory, never in workflow histories.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StagedBuildPlan {
    /// Content address of the build (also the tail of `build_dir`).
    pub ingest_hash: crate::staged::IngestHash,
    /// Index-root-relative build directory every later step works in.
    pub build_dir: String,
    /// The frozen chunk ranges, one embed activity each.
    pub chunks: Vec<crate::staged::EpisodeChunk>,
    /// Episodes in the frozen selection (the chunks partition exactly this).
    pub total_episodes: u32,
    /// A complete manifest is already sealed in the build directory: an
    /// identical resubmission of a finished build skips straight to publish.
    pub already_complete: bool,
}

/// Plans one staged ingest build and freezes it into its content-addressed
/// directory.
///
/// Resolves the camera and episode selection exactly as [`build_index`]
/// would, computes the build's content identity and hash, and freezes the
/// extended [`crate::finalize::BuildPlan`] create-if-absent — a prior or
/// concurrent submission's frozen plan wins and is adopted verbatim, so
/// every resubmission of an identical spec drives the SAME chunk ranges.
///
/// # Errors
///
/// Returns [`IndexError::InvalidConfig`] for an empty selection, invalid
/// camera/episode selections, or a frozen plan whose identity disagrees
/// (content-hash collision or a tampered directory), and
/// [`IndexError::Storage`]/[`IndexError::Json`] on object-store failures.
pub async fn plan_ingest_build(
    dataset: &Dataset,
    index_root_storage: &Storage,
    config: &ValidatedIndexConfig,
    request: PlanIngestBuildRequest,
) -> Result<StagedBuildPlan, IndexError> {
    let cameras = resolve_cameras(dataset, config.cameras.as_deref())?;
    let selected_episodes = resolve_episodes(dataset, config.episodes.as_deref())?;
    let sampled_episodes = apply_episode_sample(selected_episodes, config.episode_sample);
    let selected_episode_indices: Vec<u32> = sampled_episodes
        .iter()
        .map(|episode| episode.episode_index)
        .collect();
    if selected_episode_indices.is_empty() {
        return Err(IndexError::InvalidConfig {
            detail: "the episode selection is empty; nothing to ingest".to_owned(),
        });
    }
    let total_episodes =
        u32::try_from(selected_episode_indices.len()).map_err(|_| IndexError::InvalidConfig {
            detail: "episode count exceeds u32 range".to_owned(),
        })?;

    let identity = crate::staged::IngestBuildIdentity {
        identity_version: 0, // canonicalized() stamps the real version
        dataset_id: request.dataset_id,
        source_fingerprint: request.source_fingerprint,
        embed_model_id: request.embed_model_id.clone(),
        embed_dimensions: request.embed_dimensions,
        sample_fps: config.sample_fps,
        frame_max_dim: config.frame_max_dim,
        // The RESOLVED cameras, not the spec's `None`: a future change to a
        // dataset's camera default must move the build directory, because it
        // changes the build's content.
        cameras: Some(cameras.clone()),
        episodes: config.episodes.clone(),
        max_episodes: config
            .episode_sample
            .and_then(|sample| sample.max_episodes())
            .map(|cap| u64::try_from(cap).unwrap_or(u64::MAX)),
        max_episodes_per_task: config
            .episode_sample
            .and_then(|sample| sample.max_per_task())
            .map(|cap| u64::try_from(cap).unwrap_or(u64::MAX)),
        sample_strategy: config
            .episode_sample
            .and_then(|sample| sample.strategy())
            .map(|strategy| sample_strategy_wire_name(strategy).to_owned()),
        rebuild_salt: request.rebuild_salt,
    }
    .canonicalized();
    let ingest_hash = crate::staged::canonical_ingest_hash(&identity);
    let build_dir = crate::staged::build_dir_for_ingest_hash(&ingest_hash);
    let build_storage = index_root_storage.child(&build_dir);

    let fresh_chunks = crate::staged::partition_episode_chunks(
        u64::from(total_episodes),
        request.target_chunk_episodes,
    );
    let manifest_template = assemble_manifest(
        config,
        dataset,
        request.embed_model_id,
        usize::try_from(request.embed_dimensions).unwrap_or(usize::MAX),
        cameras,
        total_episodes,
        0,
        IndexPublicationState::Checkpoint {
            target_total_episodes: total_episodes,
        },
    );
    let plan = crate::finalize::BuildPlan {
        version: crate::finalize::BUILD_PLAN_VERSION,
        chunk_count: u32::try_from(fresh_chunks.len()).unwrap_or(u32::MAX),
        manifest_template,
        selected_episode_indices,
        ingest_identity: Some(identity.clone()),
    };
    let frozen = crate::finalize::freeze_build_plan(&build_storage, &plan).await?;
    if frozen.ingest_identity.as_ref() != Some(&identity) {
        return Err(IndexError::InvalidConfig {
            detail: format!(
                "build directory {build_dir} holds a frozen plan with a different identity; \
                 refusing to reuse it (content-hash collision or a tampered directory)"
            ),
        });
    }
    if frozen.selected_episode_indices != plan.selected_episode_indices {
        tracing::warn!(
            build_dir,
            "the frozen plan's episode selection differs from this resolution; the frozen \
             selection wins (chunks read the plan, not the dataset)"
        );
    }

    // The FROZEN plan is the single source of chunk truth: ranges derive from
    // its (selection length, chunk count) pair, never from this submission's
    // grain, so every resubmission drives identical chunk boundaries.
    let frozen_selection_len =
        u64::try_from(frozen.selected_episode_indices.len()).expect("selection length fits in u64");
    let chunks =
        crate::staged::chunk_ranges_for_chunk_count(frozen_selection_len, frozen.chunk_count);
    let already_complete = build_storage
        .get_json::<IndexManifest>(MANIFEST_FILE_NAME)
        .await?
        .is_some_and(|manifest| manifest.is_complete());
    Ok(StagedBuildPlan {
        ingest_hash,
        build_dir,
        chunks,
        total_episodes: u32::try_from(frozen.selected_episode_indices.len()).unwrap_or(u32::MAX),
        already_complete,
    })
}

/// Wire name of a sampling strategy, matching the kebab-case API mirror
/// (`EpisodeSampleStrategyDto` in `api-types`); frozen into build identities,
/// so these strings must never change meaning.
fn sample_strategy_wire_name(strategy: crate::sample::EpisodeSampleStrategy) -> &'static str {
    match strategy {
        crate::sample::EpisodeSampleStrategy::First => "first",
        crate::sample::EpisodeSampleStrategy::Uniform => "uniform",
        crate::sample::EpisodeSampleStrategy::StratifiedByTask => "stratified-by-task",
        crate::sample::EpisodeSampleStrategy::StratifiedByTaskAndLength => {
            "stratified-by-task-and-length"
        }
    }
}

async fn initialize_gpu_decode_client(
    gpu_decode_config: Option<&GpuDecodeConfig>,
) -> Result<Arc<GpuDecodeClient>, IndexError> {
    let Some(gpu_decode_config) = gpu_decode_config else {
        return Err(IndexError::InvalidConfig {
            detail: "the GPU decode sidecar is required for index builds and is not \
                     configured; set PARETO_GPU_DECODE_URL to the sidecar endpoint"
                .to_owned(),
        });
    };
    match GpuDecodeClient::new(gpu_decode_config).await {
        Ok(client) => {
            tracing::info!(
                url = gpu_decode_config.base_url(),
                request_concurrency = gpu_decode_config.request_concurrency(),
                "GPU decode sidecar is healthy"
            );
            Ok(Arc::new(client))
        }
        Err(health_check_error) => {
            let kind = health_check_error.failure_kind();
            Err(IndexError::GpuDecode {
                detail: health_check_error.to_string(),
                kind,
            })
        }
    }
}

/// Aggregate of building every (episode, camera) pair of a run.
struct EpisodesBuildOutcome {
    /// Per (episode, camera) the preview renditions written, denormalized into
    /// the episode-metadata table so the serve path knows the ladder.
    renditions_by_episode: BTreeMap<u32, BTreeMap<String, Vec<PreviewRendition>>>,
}

/// Per-episode bookkeeping for progress events when the episode's pairs are
/// built CONCURRENTLY: `EpisodeStarted` fires when its first pair begins and
/// `EpisodeFinished` (with the episode frame total) when its last pair ends.
struct EpisodeProgressEntry {
    cameras_remaining: usize,
    frames: u64,
}

/// Indexes every (episode, camera) pair with up to `config.media_concurrency`
/// pairs in flight, funneling all frame rows through ONE writer (lance appends
/// stay single-writer) and accumulating the preview renditions written.
/// Returns the outcome plus the total frame rows written.
///
/// The pairs and the row writer run as two futures on THIS task
/// (`tokio::join!`): pairs send [`FrameRow`]s over a bounded channel; the
/// writer batches and flushes them. Blocking media work runs on the blocking
/// pool inside each pair, so pair concurrency directly bounds the concurrent
/// ffmpeg processes.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn index_all_episode_cameras(
    context: &PairContext<'_>,
    table: &lancedb::Table,
    schema: &Arc<Schema>,
    embedding_dimension: i32,
    frames_total_estimate: u64,
    episodes: &[&Episode],
    cameras: &[String],
    config: &ValidatedIndexConfig,
    quarantine_budget_remaining: u32,
) -> Result<
    (
        EpisodesBuildOutcome,
        u64,
        Vec<crate::quarantine::QuarantinedEpisode>,
    ),
    IndexError,
> {
    // Bounded: backpressure from slow lance appends pauses embedding instead
    // of buffering unboundedly.
    let (row_sender, row_receiver) = mpsc::channel::<FrameWriterMessage>(ROWS_PER_LANCE_APPEND * 4);

    let episode_progress: StdMutex<HashMap<u32, EpisodeProgressEntry>> =
        StdMutex::new(HashMap::new());

    let stage_gauges = Arc::new(PipelineStageGauges::default());
    let stall_watchdog = tokio::spawn(run_pipeline_stall_watchdog(Arc::clone(&stage_gauges)));

    // Object-store datasets evict each cached video once its last pending
    // pair consumed it; the pending counts come from exactly the pairs this
    // run will build. Local sources are never evicted.
    let segment_cache_evictor = if context.dataset.is_object_store_cached() {
        let mut pending_pairs_by_file: HashMap<PathBuf, usize> = HashMap::new();
        for episode in episodes {
            for camera in cameras {
                if let Some(segment) = episode.video_segments.get(camera) {
                    *pending_pairs_by_file
                        .entry(segment.file.clone())
                        .or_insert(0) += 1;
                }
            }
        }
        Some(Arc::new(SegmentCacheEvictor::new(pending_pairs_by_file)))
    } else {
        None
    };

    let writer_future = run_frame_writer(
        FrameRowWriter {
            table: table.clone(),
            schema: Arc::clone(schema),
            embedding_dimension,
            frames_total_estimate,
            progress: context.progress,
            pending_rows: Vec::new(),
            frames_done: 0,
            quarantined_episode_indices: BTreeSet::new(),
        },
        row_receiver,
    );

    // The pair futures are materialized (boxed, with a concrete lifetime)
    // BEFORE the driving async block: building them inside a stream `.map`
    // closure trips rustc's "implementation of Send is not general enough"
    // limitation on borrow-capturing async fns. Each future is lazy — nothing
    // runs until the drive loop polls it. Each carries its (episode, camera)
    // identity so a failure can be attributed for quarantine, and its video
    // file so skipped pairs still release their cache refcount.
    let pending_pairs: Vec<PendingPair<'_>> = episodes
        .iter()
        .flat_map(|episode| cameras.iter().map(move |camera| (*episode, camera)))
        .map(|(episode, camera)| {
            let row_sender = row_sender.clone();
            let stage_gauges = Arc::clone(&stage_gauges);
            let evictor = segment_cache_evictor.clone();
            let episode_index = episode.episode_index;
            let camera_name = camera.clone();
            let video_file = episode
                .video_segments
                .get(camera)
                .map(|segment| segment.file.clone());
            let episode_progress = &episode_progress;
            let cameras_per_episode = cameras.len();
            let future: futures::future::BoxFuture<
                '_,
                (u32, String, Result<PairOutcome, IndexError>),
            > = Box::pin(async move {
                let pair_result = index_episode_camera(
                    context,
                    episode_progress,
                    cameras_per_episode,
                    episode,
                    camera,
                    config,
                    row_sender,
                    stage_gauges,
                    evictor,
                )
                .await;
                (episode_index, camera_name, pair_result)
            });
            PendingPair {
                episode_index,
                video_file,
                future,
            }
        })
        .collect();
    let pairs_future = async {
        // Manual drive loop instead of `buffer_unordered + try_collect`: on a
        // pair failure the in-flight pairs are DRAINED (not dropped), so no
        // spawn_blocking ffmpeg outlives the build, and no NEW pair starts
        // after the first fatal failure. EPISODE-SCOPED data failures do not
        // stop the build: the episode is quarantined (purged + skipped) and
        // the loop continues, up to `quarantine_budget_remaining` episodes.
        let mut pending_pairs = pending_pairs.into_iter();
        let mut in_flight = futures::stream::FuturesUnordered::new();
        let mut first_error: Option<IndexError> = None;
        let mut pair_outcomes: Vec<PairOutcome> = Vec::new();
        let mut quarantined_episode_indices: BTreeSet<u32> = BTreeSet::new();
        let mut quarantined_this_run: Vec<crate::quarantine::QuarantinedEpisode> = Vec::new();
        loop {
            while first_error.is_none() && in_flight.len() < config.media_concurrency().get() {
                match pending_pairs.next() {
                    Some(pending_pair) => {
                        if quarantined_episode_indices.contains(&pending_pair.episode_index) {
                            // Sibling pair of a quarantined episode: never
                            // launched, but its cache refcount must still be
                            // released or the shared video file never evicts.
                            if let (Some(evictor), Some(video_file)) = (
                                segment_cache_evictor.as_ref(),
                                pending_pair.video_file.as_ref(),
                            ) {
                                evictor.pair_finished_with(video_file);
                            }
                            continue;
                        }
                        in_flight.push(pending_pair.future);
                    }
                    None => break,
                }
            }
            match in_flight.next().await {
                Some((episode_index, _camera, Ok(pair_outcome))) => {
                    if quarantined_episode_indices.contains(&episode_index) {
                        continue;
                    }
                    pair_outcomes.push(pair_outcome);
                }
                Some((episode_index, camera, Err(pair_error))) => {
                    if quarantined_episode_indices.contains(&episode_index) {
                        // Another camera of an already-quarantined episode
                        // failing changes nothing.
                        continue;
                    }
                    let budget_left = u32::try_from(quarantined_this_run.len()).unwrap_or(u32::MAX)
                        < quarantine_budget_remaining;
                    let episode_scoped = crate::quarantine::error_is_episode_scoped(&pair_error);
                    if first_error.is_none() && episode_scoped && budget_left {
                        tracing::warn!(
                            episode_index,
                            camera,
                            error = %pair_error,
                            "quarantining episode after an episode-scoped data failure"
                        );
                        quarantined_episode_indices.insert(episode_index);
                        quarantined_this_run.push(crate::quarantine::QuarantinedEpisode {
                            episode_index,
                            camera,
                            detail: pair_error.to_string(),
                        });
                        // Purge through the single writer; a closed channel
                        // means the writer itself failed and its error wins.
                        let _ = row_sender
                            .send(FrameWriterMessage::QuarantineEpisode { episode_index })
                            .await;
                    } else if first_error.is_none() {
                        if episode_scoped {
                            tracing::error!(
                                quarantined = quarantined_this_run.len(),
                                budget = quarantine_budget_remaining,
                                "quarantine budget exhausted; treating the failure as fatal \
                                 (mass quarantine means a systemic problem, not data edges)"
                            );
                        }
                        first_error = Some(pair_error);
                    }
                }
                None => break,
            }
        }
        // An episode can quarantine AFTER one of its other cameras succeeded;
        // drop those stale outcomes so no artifact is derived from it.
        pair_outcomes.retain(|pair_outcome| {
            !quarantined_episode_indices.contains(&pair_outcome.episode_index)
        });
        // Explicitly finish the writer: quarantine purges hold another
        // sender clone, so channel closure cannot be the completion signal.
        let _ = row_sender.send(FrameWriterMessage::Finish).await;
        match first_error {
            Some(pair_error) => Err(pair_error),
            None => Ok((pair_outcomes, quarantined_this_run)),
        }
    };

    let (writer_result, pairs_result) = tokio::join!(writer_future, pairs_future);
    stall_watchdog.abort();
    // A writer failure closes the channel and makes every pair's send fail;
    // report the writer's root cause, not the pairs' secondary send errors.
    let frames_indexed = writer_result?;
    let (pair_outcomes, quarantined_this_run) = pairs_result?;

    Ok((
        summarize_pair_outcomes(pair_outcomes),
        frames_indexed,
        quarantined_this_run,
    ))
}

fn summarize_pair_outcomes(pair_outcomes: Vec<PairOutcome>) -> EpisodesBuildOutcome {
    let mut renditions_by_episode: BTreeMap<u32, BTreeMap<String, Vec<PreviewRendition>>> =
        BTreeMap::new();
    for pair_outcome in pair_outcomes {
        renditions_by_episode
            .entry(pair_outcome.episode_index)
            .or_default()
            .insert(pair_outcome.camera, pair_outcome.renditions);
    }
    EpisodesBuildOutcome {
        renditions_by_episode,
    }
}

async fn replace_episode_metadata_table(
    connection: &lancedb::Connection,
    storage: &Storage,
    episode_metadata: &IndexEpisodeMeta,
) -> Result<(), IndexError> {
    let metadata_batch =
        crate::episode_metadata_table::episode_metadata_record_batch(episode_metadata)?;
    let metadata_table = connection
        .create_table(
            crate::episode_metadata_table::EPISODE_METADATA_TABLE,
            vec![metadata_batch],
        )
        .mode(lancedb::database::CreateTableMode::Overwrite)
        .execute()
        .await?;
    metadata_table
        .create_index(
            &["key"],
            lancedb::index::Index::BTree(lancedb::index::scalar::BTreeIndexBuilder::default()),
        )
        .execute()
        .await?;
    crate::episode_metadata_table::synchronize_episode_metadata_revision(connection, storage)
        .await?;
    Ok(())
}

/// The manifest both publication paths write; publication state is the only
/// field that differs between a checkpoint and the final write.
#[allow(clippy::too_many_arguments)]
fn assemble_manifest(
    config: &ValidatedIndexConfig,
    dataset: &Dataset,
    embedding_model_id: String,
    embedding_dimension: usize,
    cameras_indexed: Vec<String>,
    total_episodes: u32,
    total_frames_indexed: u64,
    publication_state: IndexPublicationState,
) -> IndexManifest {
    IndexManifest {
        version: SUPPORTED_MANIFEST_VERSION,
        // The stable reopen identity: the canonical local path for a local
        // source, or the object-store URI (e.g. gs://…) for an object-store
        // source — NOT the temp materialization cache.
        dataset_root: dataset.root_identifier(),
        embedding_model_id,
        embedding_dimension,
        sample_fps: config.sample_fps,
        frame_max_dim: config.frame_max_dim,
        // The base rung; the per-camera ladder lives in the episode sidecar.
        // Reading the PARSED ladder is what makes this total — the raw
        // `IndexConfig::preview_heights` reachable through `Deref` would need
        // a fallback for an empty ladder this config has already ruled out.
        preview_height: config.preview_heights().shortest(),
        cameras_indexed,
        total_episodes,
        total_frames_indexed,
        created_at_unix_secs: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
        publication_state,
    }
}

/// The result of building one (episode, camera) pair: which pair it was, its
/// frame count, and the preview renditions written for it (one per rung).
struct PairOutcome {
    episode_index: u32,
    camera: String,
    renditions: Vec<PreviewRendition>,
}

/// One not-yet-launched (episode, camera) pair, carrying enough identity for
/// the drive loop to skip pairs of quarantined episodes without polling them.
struct PendingPair<'a> {
    episode_index: u32,
    /// The pair's source video (shared, concatenated files are common), used
    /// to release the segment-cache refcount when the pair is skipped.
    video_file: Option<PathBuf>,
    future: futures::future::BoxFuture<'a, (u32, String, Result<PairOutcome, IndexError>)>,
}

/// One encoded preview rendition returned from a blocking ffmpeg stage: the
/// rung height and the clip bytes to store.
type EncodedRendition = (u32, Vec<u8>);

/// Builds one (episode, camera) pair: sample source frames on the blocking
/// pool, embed them and send every [`FrameRow`] to the single writer, then
/// stream-copy the native preview and upload it. Embedding deliberately starts
/// before any speculative preview work so remote GPUs never wait behind a
/// local downscale encode.
/// Emits `EpisodeStarted`/`EpisodeFinished` around the episode's FIRST/LAST
/// pair via the shared `episode_progress` bookkeeping (pairs of one episode
/// can interleave under concurrency).
#[allow(clippy::too_many_arguments)]
async fn index_episode_camera(
    context: &PairContext<'_>,
    episode_progress: &StdMutex<HashMap<u32, EpisodeProgressEntry>>,
    cameras_per_episode: usize,
    episode: &Episode,
    camera: &str,
    config: &IndexConfig,
    row_sender: mpsc::Sender<FrameWriterMessage>,
    stage_gauges: Arc<PipelineStageGauges>,
    segment_cache_evictor: Option<Arc<SegmentCacheEvictor>>,
) -> Result<PairOutcome, IndexError> {
    let episode_index = episode.episode_index;
    if mark_episode_pair_started(episode_progress, episode_index, cameras_per_episode) {
        (context.progress)(IndexProgress::EpisodeStarted { episode_index });
    }

    let segment =
        episode
            .video_segments
            .get(camera)
            .ok_or_else(|| IndexError::MissingCameraSegment {
                episode_index,
                camera: camera.to_owned(),
            })?;
    // All media consumers need a LOCAL file. Object-store downloads are lazy:
    // distinct video objects overlap up to the bounded fetch concurrency,
    // while episode windows sharing one concatenated file join the same
    // per-destination single flight.
    let segment_file = {
        let _in_download = stage_gauges.enter(PairStage::Downloading);
        context
            .segment_download_coordinator
            .ensure_segment_local(context.dataset, segment)
            .await?
    };
    tracing::debug!(
        episode_index,
        camera,
        file = %segment_file.display(),
        from_timestamp = segment.from_timestamp,
        to_timestamp = segment.to_timestamp,
        "indexing episode camera segment"
    );

    let sampled_frames = {
        let _in_sampling = stage_gauges.enter(PairStage::Sampling);
        sample_embedding_frames(
            &context.gpu_decode_client,
            &segment_file,
            segment.from_timestamp,
            segment.to_timestamp,
            config.sample_fps,
            config.frame_max_dim,
            context.dataset_fps,
            episode_index,
            camera,
        )
        .await?
    };

    let task_column_value = episode_task_column_value(episode);
    let frames_indexed = {
        let _in_embedding = stage_gauges.enter(PairStage::Embedding);
        context
            .embed_and_send_frames(
                episode_index,
                camera,
                &task_column_value,
                sampled_frames,
                &row_sender,
            )
            .await?
    };

    let renditions = {
        let _in_previewing = stage_gauges.enter(PairStage::Previewing);
        let (native_codec, native_preview_renditions) = tokio::task::spawn_blocking({
            let segment_file = segment_file.clone();
            let (from_timestamp, to_timestamp) = (segment.from_timestamp, segment.to_timestamp);
            move || build_native_preview_rendition(&segment_file, from_timestamp, to_timestamp)
        })
        .await
        .map_err(join_error_to_index_error)??;

        let mut renditions = Vec::with_capacity(native_preview_renditions.len());
        for (rung_height, preview_bytes) in native_preview_renditions {
            let preview_key = paths::preview_storage_key(episode_index, camera, rung_height);
            context
                .storage
                .put_bytes(&preview_key, preview_bytes)
                .await?;
            renditions.push(PreviewRendition {
                height: rung_height,
                codec: native_codec,
                rel_path: paths::preview_rel_path(episode_index, camera, rung_height),
            });
        }
        renditions
    };

    // This pair is fully done with its video file (frames sampled, previews
    // rendered): release its claim so the cache can evict the file once the
    // last sibling pair finishes.
    if let Some(evictor) = &segment_cache_evictor {
        evictor.pair_finished_with(&segment.file);
    }
    stage_gauges.record_pair_completed();

    if let Some(frames) =
        mark_episode_pair_finished(episode_progress, episode_index, frames_indexed)
    {
        (context.progress)(IndexProgress::EpisodeFinished {
            episode_index,
            frames,
        });
    }

    Ok(PairOutcome {
        episode_index,
        camera: camera.to_owned(),
        renditions,
    })
}

/// Records that one of `episode_index`'s pairs began; returns `true` exactly
/// once per episode — when its FIRST pair begins (the `EpisodeStarted` edge).
fn mark_episode_pair_started(
    episode_progress: &StdMutex<HashMap<u32, EpisodeProgressEntry>>,
    episode_index: u32,
    cameras_per_episode: usize,
) -> bool {
    let mut progress_map = episode_progress.lock().expect("episode progress poisoned");
    if progress_map.contains_key(&episode_index) {
        return false;
    }
    progress_map.insert(
        episode_index,
        EpisodeProgressEntry {
            cameras_remaining: cameras_per_episode,
            frames: 0,
        },
    );
    true
}

/// Records that one of `episode_index`'s pairs finished with `frames_indexed`
/// frames; returns the episode's frame total exactly once — when its LAST pair
/// finishes (the `EpisodeFinished` edge).
fn mark_episode_pair_finished(
    episode_progress: &StdMutex<HashMap<u32, EpisodeProgressEntry>>,
    episode_index: u32,
    frames_indexed: u64,
) -> Option<u64> {
    let mut progress_map = episode_progress.lock().expect("episode progress poisoned");
    let entry = progress_map
        .get_mut(&episode_index)
        .expect("episode entry present after start");
    entry.frames += frames_indexed;
    entry.cameras_remaining -= 1;
    (entry.cameras_remaining == 0).then_some(entry.frames)
}

/// Produce the requested NATIVE preview renditions for one pair. Downscale
/// rungs are intentionally ignored during ingest and are added later by the
/// preview backfill. Native rungs are always stream-copied at source quality;
/// accepting the source keyframe boundary is preferable to putting an h264
/// encode back onto the critical path. Returns `(height, bytes)` ascending.
fn build_preview_renditions(
    segment_file: &Path,
    from_timestamp: f64,
    to_timestamp: f64,
    rungs: &[u32],
    source_height: u32,
) -> Result<Vec<EncodedRendition>, IndexError> {
    let native_rungs = select_native_preview_rungs(rungs, source_height);
    let mut renditions: Vec<EncodedRendition> = Vec::with_capacity(native_rungs.len());
    for rung_height in native_rungs {
        let preview_bytes = crate::preview_artifact::copy_native_preview_bytes(
            segment_file,
            from_timestamp,
            to_timestamp,
            rung_height,
        )?;
        renditions.push((rung_height, preview_bytes));
    }
    Ok(renditions)
}

/// Selects the deduplicated, ascending source-resolution rungs that ingest may
/// stream-copy. Every genuine downscale remains absent until backfill.
fn select_native_preview_rungs(rungs: &[u32], source_height: u32) -> Vec<u32> {
    let mut native_rungs: Vec<u32> = rungs
        .iter()
        .copied()
        .filter(|rung_height| *rung_height == source_height)
        .collect();
    native_rungs.sort_unstable();
    native_rungs.dedup();
    native_rungs
}

/// Samples embedding frames through the persistent GPU sidecar (the only
/// decode path). Every sidecar failure surviving the client's retry budget
/// aborts the build.
#[allow(clippy::too_many_arguments)]
async fn sample_embedding_frames(
    gpu_decode_client: &GpuDecodeClient,
    segment_file: &Path,
    from_timestamp: f64,
    to_timestamp: f64,
    sample_fps: f64,
    frame_max_dim: u32,
    dataset_fps: f64,
    episode_index: u32,
    camera: &str,
) -> Result<Vec<SampledFrame>, IndexError> {
    let frame_samples = match gpu_decode_client
        .decode_clip(
            segment_file,
            from_timestamp,
            to_timestamp,
            sample_fps,
            frame_max_dim,
            dataset_fps,
        )
        .await
    {
        Ok(frame_samples) => frame_samples,
        Err(gpu_decode_error) => {
            return Err(IndexError::GpuDecode {
                kind: gpu_decode_error.failure_kind(),
                detail: format!(
                    "episode {episode_index}, camera {camera:?}, file {}: \
                     {gpu_decode_error}",
                    segment_file.display()
                ),
            });
        }
    };

    Ok(assign_sampled_frame_ids(
        frame_samples,
        episode_index,
        camera,
    ))
}

fn assign_sampled_frame_ids(
    frame_samples: Vec<pareto_media::FrameSample>,
    episode_index: u32,
    camera: &str,
) -> Vec<SampledFrame> {
    let mut sampled_frames = Vec::with_capacity(frame_samples.len());
    for (sample_ordinal, frame_sample) in (0_u32..).zip(frame_samples) {
        sampled_frames.push(SampledFrame {
            frame_id: paths::frame_id(episode_index, camera, sample_ordinal),
            t_episode_sec: frame_sample.t_sec,
            jpeg: frame_sample.jpeg,
        });
    }
    sampled_frames
}

/// Blocking: produces the one native-resolution preview retained on the
/// critical path. Smaller configured rungs are backfilled after publication.
/// Builds the native rung and reports the codec it carries. The rung is a
/// STREAM COPY, so its codec is whatever the dataset shipped — recording it
/// here is what lets a client know, without probing, whether the rung is
/// playable in its browser.
fn build_native_preview_rendition(
    segment_file: &Path,
    from_timestamp: f64,
    to_timestamp: f64,
) -> Result<(PreviewCodec, Vec<EncodedRendition>), IndexError> {
    let source_info = pareto_media::probe(segment_file)?;
    if source_info.height == 0 {
        return Err(IndexError::InvalidConfig {
            detail: "cannot build a native preview for a zero-height video".to_owned(),
        });
    }
    let renditions = build_preview_renditions(
        segment_file,
        from_timestamp,
        to_timestamp,
        &[source_info.height],
        source_info.height,
    )?;
    Ok((
        PreviewCodec::from_source_codec_name(&source_info.codec),
        renditions,
    ))
}

/// Builds the denormalized per-episode metadata snapshot from the dataset being
/// indexed: each indexed episode's tasks, length, and the indexed cameras it
/// actually has a video segment for, plus the dataset fps (for duration math).
/// The camera filter mirrors what the serve path used to compute at query time
/// from the raw dataset, so a search hit enriched from the sidecar matches one
/// enriched from the dataset. The dataset's depth cameras are recorded the same
/// way (segment-filtered) but stay OUT of `cameras`: they are never embedded;
/// the previews backfill later colorizes them into the shared renditions map.
fn build_episode_meta(
    episodes: &[&Episode],
    cameras: &[String],
    depth_cameras: &[String],
    dataset_fps: f64,
    renditions_by_episode: &BTreeMap<u32, BTreeMap<String, Vec<PreviewRendition>>>,
    representative_preview_frames_by_episode: &BTreeMap<u32, Vec<RepresentativePreviewFrame>>,
) -> IndexEpisodeMeta {
    let episodes = episodes
        .iter()
        .map(|episode| {
            let episode_cameras: Vec<String> = cameras
                .iter()
                .filter(|camera| episode.video_segments.contains_key(*camera))
                .cloned()
                .collect();
            let episode_depth_cameras: Vec<String> = depth_cameras
                .iter()
                .filter(|camera| episode.video_segments.contains_key(*camera))
                .cloned()
                .collect();
            // The renditions written for this episode's cameras (ascending by
            // height per camera, as emitted by index_episode_camera).
            let preview_renditions = renditions_by_episode
                .get(&episode.episode_index)
                .cloned()
                .unwrap_or_default();
            EpisodeMeta {
                episode_index: episode.episode_index,
                tasks: episode.tasks.clone(),
                length_frames: episode.length_frames,
                cameras: episode_cameras,
                depth_cameras: episode_depth_cameras,
                preview_renditions,
                representative_preview_frames: representative_preview_frames_by_episode
                    .get(&episode.episode_index)
                    .cloned()
                    .unwrap_or_default(),
            }
        })
        .collect();
    IndexEpisodeMeta {
        fps: dataset_fps,
        episodes,
    }
}

async fn materialize_representative_preview_frames(
    frames_table: &lancedb::Table,
    episodes: &[&Episode],
    cameras: &[String],
) -> Result<BTreeMap<u32, Vec<RepresentativePreviewFrame>>, IndexError> {
    let first_indexed_camera_by_episode = episodes
        .iter()
        .filter_map(|episode| {
            cameras
                .iter()
                .find(|camera| episode.video_segments.contains_key(*camera))
                .map(|first_camera| (episode.episode_index, first_camera.clone()))
        })
        .collect();
    crate::preview_frames::representative_preview_frames_by_episode_from_table(
        frames_table,
        &first_indexed_camera_by_episode,
        REPRESENTATIVE_PREVIEW_FRAME_COUNT,
    )
    .await
}

/// Value stored in the denormalized `task` column of [`crate::FRAMES_TABLE`].
/// Canonical datasets contribute family, instruction, and source labels;
/// legacy datasets contribute every source task as before.
fn episode_task_column_value(episode: &Episode) -> String {
    episode.searchable_task_text()
}

/// One sampled frame after JPEG encode, ready for the thumbnail write and
/// embedding.
struct SampledFrame {
    frame_id: String,
    /// Episode-relative timestamp (0 = episode start).
    t_episode_sec: f64,
    jpeg: Vec<u8>,
}

/// One row of the `frames` table.
pub(crate) struct FrameRow {
    pub(crate) frame_id: String,
    pub(crate) episode_index: i64,
    pub(crate) camera: String,
    pub(crate) t_sec: f32,
    pub(crate) frame_index: i64,
    /// Every episode task joined with `'\n'` (see [`episode_task_column_value`]).
    pub(crate) task: String,
    pub(crate) vector: Vec<f32>,
}

/// Commands consumed by the one Lance writer.
enum FrameWriterMessage {
    Row(FrameRow),
    /// Test-only durability barrier: commits everything buffered so a test
    /// can assert on the purge of already-committed rows. Production writers
    /// flush on batch size and on [`Self::Finish`] only.
    #[cfg(test)]
    Flush {
        acknowledgement: tokio::sync::oneshot::Sender<Result<(), String>>,
    },
    /// Purge every row of a quarantined episode: pending rows are dropped,
    /// committed rows are deleted, and any row arriving later (from a pair of
    /// the same episode still in flight) is silently discarded.
    QuarantineEpisode {
        episode_index: u32,
    },
    Finish,
}

/// Lazy object-store materialization shared by every pair in one build.
///
/// A destination-specific mutex protects `Storage::get_to_file`'s fixed
/// `.partial` path and lets followers observe the atomically-renamed completed
/// file. The semaphore is acquired only by the path leader after the
/// destination lock, so many episodes waiting on one concatenated video cannot
/// occupy every permit and starve unrelated files.
#[derive(Debug)]
struct SegmentDownloadCoordinator {
    concurrent_download_permits: Semaphore,
    destination_locks: TokioMutex<HashMap<PathBuf, Arc<TokioMutex<()>>>>,
}

impl SegmentDownloadCoordinator {
    fn new(maximum_concurrent_downloads: usize) -> Self {
        debug_assert!(maximum_concurrent_downloads > 0);
        Self {
            concurrent_download_permits: Semaphore::new(maximum_concurrent_downloads),
            destination_locks: TokioMutex::new(HashMap::new()),
        }
    }

    async fn ensure_segment_local(
        &self,
        dataset: &Dataset,
        segment: &pareto_lerobot::VideoSegment,
    ) -> Result<PathBuf, IndexError> {
        self.materialize_destination(&segment.file, || async {
            dataset.ensure_segment_local(segment).await
        })
        .await
        .map_err(IndexError::from)
    }

    async fn materialize_destination<MaterializationError, Materialize, MaterializeFuture>(
        &self,
        destination_path: &Path,
        materialize_if_missing: Materialize,
    ) -> Result<PathBuf, MaterializationError>
    where
        Materialize: FnOnce() -> MaterializeFuture,
        MaterializeFuture: Future<Output = Result<PathBuf, MaterializationError>>,
    {
        let destination_lock = {
            let mut destination_locks = self.destination_locks.lock().await;
            Arc::clone(
                destination_locks
                    .entry(destination_path.to_path_buf())
                    .or_insert_with(|| Arc::new(TokioMutex::new(()))),
            )
        };
        let _destination_guard = destination_lock.lock().await;
        if destination_path.exists() {
            return Ok(destination_path.to_path_buf());
        }

        let _download_permit = self
            .concurrent_download_permits
            .acquire()
            .await
            .expect("segment download semaphore is never closed");
        materialize_if_missing().await
    }
}

/// How often the pipeline watchdog logs the live stage occupancy.
const PIPELINE_GAUGE_LOG_INTERVAL: Duration = Duration::from_mins(1);
/// No pair completion for this long escalates the gauge log to an ERROR with
/// full stage occupancy — the self-diagnosis a silent wedge needs (48 pairs
/// in flight going collectively quiet for 5 minutes is never legitimate).
const PIPELINE_STALL_ESCALATION: Duration = Duration::from_mins(5);

/// Live occupancy of each pipeline stage across all in-flight pairs. When
/// the build goes quiet, these gauges answer "WHERE is it stuck" from the
/// logs alone — the question a frozen `frames_done` heartbeat cannot.
#[derive(Debug, Default)]
struct PipelineStageGauges {
    /// Pairs waiting on (or streaming) their video-file download.
    downloading: AtomicUsize,
    /// Pairs decoding + sampling frames from their local video segment.
    sampling: AtomicUsize,
    /// Pairs embedding sampled frames (includes waiting on the embed
    /// semaphore, so saturation here also reveals an undersized
    /// `embed_concurrency`).
    embedding: AtomicUsize,
    /// Pairs building/uploading native preview renditions.
    previewing: AtomicUsize,
    /// Pairs finished since the build started.
    pairs_completed: AtomicUsize,
}

/// The pipeline stages a pair moves through, in order.
#[derive(Debug, Clone, Copy)]
enum PairStage {
    Downloading,
    Sampling,
    Embedding,
    Previewing,
}

impl PipelineStageGauges {
    fn stage_counter(&self, stage: PairStage) -> &AtomicUsize {
        match stage {
            PairStage::Downloading => &self.downloading,
            PairStage::Sampling => &self.sampling,
            PairStage::Embedding => &self.embedding,
            PairStage::Previewing => &self.previewing,
        }
    }

    /// Marks one pair inside `stage` until the guard drops (RAII keeps the
    /// occupancy exact on every exit path, including errors).
    fn enter(self: &Arc<Self>, stage: PairStage) -> StageOccupancyGuard {
        self.stage_counter(stage).fetch_add(1, Ordering::Relaxed);
        StageOccupancyGuard {
            gauges: Arc::clone(self),
            stage,
        }
    }

    fn record_pair_completed(&self) {
        self.pairs_completed.fetch_add(1, Ordering::Relaxed);
    }
}

struct StageOccupancyGuard {
    gauges: Arc<PipelineStageGauges>,
    stage: PairStage,
}

impl Drop for StageOccupancyGuard {
    fn drop(&mut self) {
        self.gauges
            .stage_counter(self.stage)
            .fetch_sub(1, Ordering::Relaxed);
    }
}

/// Periodically logs the stage occupancy; escalates to ERROR when pair
/// completions stop for [`PIPELINE_STALL_ESCALATION`]. Runs as a spawned
/// task for the duration of [`index_all_episode_cameras`] (aborted on exit).
async fn run_pipeline_stall_watchdog(gauges: Arc<PipelineStageGauges>) {
    let mut last_seen_completions = gauges.pairs_completed.load(Ordering::Relaxed);
    let mut last_advance = tokio::time::Instant::now();
    loop {
        tokio::time::sleep(PIPELINE_GAUGE_LOG_INTERVAL).await;
        let completions_now = gauges.pairs_completed.load(Ordering::Relaxed);
        if completions_now != last_seen_completions {
            last_seen_completions = completions_now;
            last_advance = tokio::time::Instant::now();
        }
        let quiet_for = last_advance.elapsed();
        let downloading = gauges.downloading.load(Ordering::Relaxed);
        let sampling = gauges.sampling.load(Ordering::Relaxed);
        let embedding = gauges.embedding.load(Ordering::Relaxed);
        let previewing = gauges.previewing.load(Ordering::Relaxed);
        if quiet_for >= PIPELINE_STALL_ESCALATION {
            tracing::error!(
                downloading,
                sampling,
                embedding,
                previewing,
                pairs_completed = completions_now,
                quiet_secs = quiet_for.as_secs(),
                "media pipeline made no pair progress; stage occupancy above shows where it is stuck"
            );
        } else {
            tracing::debug!(
                downloading,
                sampling,
                embedding,
                previewing,
                pairs_completed = completions_now,
                "media pipeline stage occupancy"
            );
        }
    }
}

/// Deletes each downloaded video file from the local cache as soon as its
/// LAST pending (episode, camera) pair finished with it. Only constructed
/// for object-store-cached datasets ([`Dataset::is_object_store_cached`]) —
/// the file is a re-downloadable cache entry, never a source. Without this,
/// a multi-TB dataset exhausts the worker's disk long before its shard
/// completes.
struct SegmentCacheEvictor {
    pending_pairs_by_file: StdMutex<HashMap<PathBuf, usize>>,
}

impl SegmentCacheEvictor {
    fn new(pending_pairs_by_file: HashMap<PathBuf, usize>) -> Self {
        Self {
            pending_pairs_by_file: StdMutex::new(pending_pairs_by_file),
        }
    }

    /// Records that one pair finished with `video_file`; evicts the file when
    /// it was the last. Best-effort: a failed removal only warns (disk
    /// pressure returns, correctness does not change).
    fn pair_finished_with(&self, video_file: &Path) {
        let evict_now = {
            let mut pending = self
                .pending_pairs_by_file
                .lock()
                .expect("segment eviction map poisoned");
            match pending.get_mut(video_file) {
                Some(remaining) => {
                    *remaining = remaining.saturating_sub(1);
                    if *remaining == 0 {
                        pending.remove(video_file);
                        true
                    } else {
                        false
                    }
                }
                None => false,
            }
        };
        if evict_now {
            match std::fs::remove_file(video_file) {
                Ok(()) => {
                    tracing::debug!(file = %video_file.display(), "evicted consumed video from the cache");
                }
                // Never downloaded (all its pairs were resume-pruned…) or
                // already gone — nothing to reclaim.
                Err(remove_error) if remove_error.kind() == std::io::ErrorKind::NotFound => {}
                Err(remove_error) => {
                    tracing::warn!(
                        file = %video_file.display(),
                        error = %remove_error,
                        "could not evict consumed video from the cache"
                    );
                }
            }
        }
    }
}

/// IMMUTABLE state shared by every concurrently built (episode, camera) pair.
/// All per-run mutability lives in the single [`FrameRowWriter`] (row appends)
/// and the episode-progress map — pairs themselves only read.
struct PairContext<'a> {
    /// The dataset being indexed, used to resolve video segments to LOCAL files
    /// (a no-op for a local source; an on-demand download for an object-store
    /// source) before handing them to ffmpeg.
    dataset: &'a Dataset,
    storage: &'a Storage,
    provider: Arc<dyn EmbeddingProvider>,
    /// GLOBAL cap on in-flight embedding batches across all pairs.
    embed_semaphore: Arc<Semaphore>,
    embed_concurrency: usize,
    /// Bounds distinct object downloads and single-flights episode windows
    /// backed by the same concatenated video file.
    segment_download_coordinator: SegmentDownloadCoordinator,
    /// Healthy persistent GPU decode sidecar. REQUIRED: `build_index` fails at
    /// startup when it is unconfigured or unhealthy, and every decode failure
    /// (after the client's own retry budget) aborts the build.
    gpu_decode_client: Arc<GpuDecodeClient>,
    dataset_fps: f64,
    progress: &'a (dyn Fn(IndexProgress) + Send + Sync),
}

impl<'a> PairContext<'a> {
    /// The standard pair context for one build or chunk run: one global
    /// embed cap, one bounded download coordinator, assets through `storage`.
    fn for_config(
        dataset: &'a Dataset,
        storage: &'a Storage,
        provider: Arc<dyn EmbeddingProvider>,
        gpu_decode_client: Arc<GpuDecodeClient>,
        config: &ValidatedIndexConfig,
        progress: &'a (dyn Fn(IndexProgress) + Send + Sync),
    ) -> Self {
        Self {
            dataset,
            storage,
            provider,
            embed_semaphore: Arc::new(Semaphore::new(config.embed_concurrency().get())),
            embed_concurrency: config.embed_concurrency,
            segment_download_coordinator: SegmentDownloadCoordinator::new(
                config
                    .media_concurrency()
                    .get()
                    .min(MAX_CONCURRENT_SEGMENT_DOWNLOADS),
            ),
            gpu_decode_client,
            dataset_fps: dataset.fps(),
            progress,
        }
    }
}

impl PairContext<'_> {
    /// Embeds `sampled_frames` in provider-sized BATCHES and SENDS each
    /// resulting row to the single writer, writing each thumbnail object as a
    /// batch completes. Returns the frame count.
    ///
    /// Frames are grouped into chunks of [`EmbeddingProvider::max_batch_size`]
    /// and each chunk becomes ONE batched [`EmbeddingProvider::embed_images_jpeg`]
    /// call — the GPU-throughput win for batch-capable providers (SigLIP).
    /// Batch fan-out is bounded twice: locally by `embed_concurrency` (a
    /// single pair never floods) and globally by `embed_semaphore` (pair
    /// parallelism never multiplies provider pressure). Each row carries its
    /// own `(frame_id, t_episode_sec)`, so batches may complete out of order
    /// without affecting correctness.
    async fn embed_and_send_frames(
        &self,
        episode_index: u32,
        camera: &str,
        task: &str,
        sampled_frames: Vec<SampledFrame>,
        row_sender: &mpsc::Sender<FrameWriterMessage>,
    ) -> Result<u64, IndexError> {
        let frame_count = u64::try_from(sampled_frames.len()).unwrap_or(u64::MAX);
        let storage = self.storage;
        let batch_size = self.provider.max_batch_size().max(1);
        let frame_batches = chunk_frames_into_batches(sampled_frames, batch_size);

        let mut embed_stream =
            futures::stream::iter(frame_batches.into_iter().map(|frame_batch| {
                let provider = Arc::clone(&self.provider);
                let embed_semaphore = Arc::clone(&self.embed_semaphore);
                async move {
                    // Hold the GPU-throttling permit ONLY across the embed call.
                    // Thumbnail uploads (slow object-store round-trips) then run
                    // WITHOUT a permit, so a permit — one of the few slots that
                    // keep the embedding service busy — is never occupied by a
                    // write instead of an embed.
                    let embedded_with_jpegs = {
                        let _embed_permit = embed_semaphore
                            .acquire()
                            .await
                            .expect("embed semaphore never closed");
                        embed_frame_batch(provider.as_ref(), frame_batch).await?
                    };
                    upload_thumbnails_and_collect_rows(storage, embedded_with_jpegs).await
                }
            }))
            .buffer_unordered(self.embed_concurrency);

        while let Some(batch_result) = embed_stream.next().await {
            self.send_embedded_frame_rows(episode_index, camera, task, batch_result?, row_sender)
                .await?;
        }
        Ok(frame_count)
    }

    async fn send_embedded_frame_rows(
        &self,
        episode_index: u32,
        camera: &str,
        task: &str,
        embedded_frames: Vec<EmbeddedFrame>,
        row_sender: &mpsc::Sender<FrameWriterMessage>,
    ) -> Result<(), IndexError> {
        for embedded_frame in embedded_frames {
            let EmbeddedFrame {
                frame_id,
                t_episode_sec,
                mut embedding,
            } = embedded_frame;
            l2_normalize(&mut embedding);
            // Timestamps and frame indices are tiny numbers; the casts cannot
            // truncate meaningfully.
            #[allow(clippy::cast_possible_truncation)]
            let row = FrameRow {
                frame_id,
                episode_index: i64::from(episode_index),
                camera: camera.to_owned(),
                t_sec: t_episode_sec as f32,
                frame_index: (t_episode_sec * self.dataset_fps).round() as i64,
                task: task.to_owned(),
                vector: embedding,
            };
            // A send failure means the writer terminated (its root-cause error
            // surfaces from index_all_episode_cameras); abort the pair.
            if row_sender.send(FrameWriterMessage::Row(row)).await.is_err() {
                return Err(IndexError::InvalidConfig {
                    detail: "frame-row writer terminated before the pair finished".to_owned(),
                });
            }
        }
        Ok(())
    }
}

/// The SINGLE writer of the frames table: receives rows from every pair,
/// buffers them, appends in [`ROWS_PER_LANCE_APPEND`] batches, and emits the
/// [`IndexProgress::FramesEmbedded`] counter.
struct FrameRowWriter<'a> {
    table: lancedb::Table,
    schema: Arc<Schema>,
    embedding_dimension: i32,
    frames_total_estimate: u64,
    progress: &'a (dyn Fn(IndexProgress) + Send + Sync),
    pending_rows: Vec<FrameRow>,
    frames_done: u64,
    /// Episodes whose rows must never reach the table again (quarantined
    /// mid-build). Rows of these episodes arriving after the purge are
    /// dropped; see [`FrameWriterMessage::QuarantineEpisode`].
    quarantined_episode_indices: BTreeSet<i64>,
}

impl FrameRowWriter<'_> {
    async fn append(&mut self, row: FrameRow) -> Result<(), IndexError> {
        if self
            .quarantined_episode_indices
            .contains(&row.episode_index)
        {
            return Ok(());
        }
        self.pending_rows.push(row);
        if self.pending_rows.len() >= ROWS_PER_LANCE_APPEND {
            self.flush_pending_rows().await?;
        }
        self.frames_done += 1;
        (self.progress)(IndexProgress::FramesEmbedded {
            frames_done: self.frames_done,
            frames_total_estimate: self.frames_total_estimate,
        });
        Ok(())
    }

    async fn flush_pending_rows(&mut self) -> Result<(), IndexError> {
        if self.pending_rows.is_empty() {
            return Ok(());
        }
        let rows = std::mem::take(&mut self.pending_rows);
        let row_count = rows.len();
        let batch = frame_rows_to_record_batch(&self.schema, self.embedding_dimension, rows)?;
        tracing::debug!(row_count, "committing frames.lance append");
        with_step_timeout(
            "frames_lance_commit",
            || format!("{row_count}-row frames.lance append"),
            async {
                self.table.add(batch).execute().await?;
                Ok(())
            },
        )
        .await?;
        Ok(())
    }

    /// Purges one quarantined episode: drops its pending rows, deletes its
    /// committed rows, and remembers the episode so late-arriving rows (from
    /// same-episode pairs still in flight) are discarded. Runs on the single
    /// writer, so the delete never races an append.
    async fn quarantine_episode(&mut self, episode_index: u32) -> Result<(), IndexError> {
        let episode_index = i64::from(episode_index);
        self.quarantined_episode_indices.insert(episode_index);
        self.pending_rows
            .retain(|row| row.episode_index != episode_index);
        with_step_timeout(
            "quarantine_episode_delete",
            || format!("delete frames of quarantined episode {episode_index}"),
            async {
                self.table
                    .delete(&format!("episode_index = {episode_index}"))
                    .await?;
                Ok(())
            },
        )
        .await
    }
}

async fn run_frame_writer(
    mut writer: FrameRowWriter<'_>,
    mut message_receiver: mpsc::Receiver<FrameWriterMessage>,
) -> Result<u64, IndexError> {
    while let Some(message) = message_receiver.recv().await {
        match message {
            FrameWriterMessage::Row(row) => writer.append(row).await?,
            FrameWriterMessage::QuarantineEpisode { episode_index } => {
                writer.quarantine_episode(episode_index).await?;
            }
            #[cfg(test)]
            FrameWriterMessage::Flush { acknowledgement } => {
                if let Err(flush_error) = writer.flush_pending_rows().await {
                    let _ = acknowledgement.send(Err(flush_error.to_string()));
                    return Err(flush_error);
                }
                let _ = acknowledgement.send(Ok(()));
            }
            FrameWriterMessage::Finish => {
                writer.flush_pending_rows().await?;
                break;
            }
        }
    }
    Ok(writer.frames_done)
}

/// One embedded frame ready to become a table row after thumbnail persistence.
struct EmbeddedFrame {
    frame_id: String,
    t_episode_sec: f64,
    embedding: Vec<f32>,
}

/// One embedded frame still carrying its thumbnail between embedding and
/// object-store persistence.
struct EmbeddedFrameWithThumbnail {
    frame_id: String,
    t_episode_sec: f64,
    thumbnail_jpeg: Vec<u8>,
    embedding: Vec<f32>,
}

/// Concurrent thumbnail uploads per embedded batch. Uploads hold NO embed
/// permit, so this only bounds object-store fan-out within one batch.
const THUMBNAIL_UPLOAD_CONCURRENCY: usize = 16;

/// Uploads every frame's thumbnail object CONCURRENTLY (holding no embed permit)
/// and returns the writer rows `(frame_id, t_episode_sec, embedding)`. Rows come
/// back in completion order; each row is self-describing, so order does not
/// matter downstream.
async fn upload_thumbnails_and_collect_rows(
    storage: &Storage,
    embedded_frames: Vec<EmbeddedFrameWithThumbnail>,
) -> Result<Vec<EmbeddedFrame>, IndexError> {
    futures::stream::iter(
        embedded_frames
            .into_iter()
            .map(|embedded_frame| async move {
                let EmbeddedFrameWithThumbnail {
                    frame_id,
                    t_episode_sec,
                    thumbnail_jpeg,
                    embedding,
                } = embedded_frame;
                let thumb_key = paths::thumb_storage_key(&frame_id);
                let thumb_key_for_context = thumb_key.clone();
                with_step_timeout(
                    "thumbnail_upload",
                    move || format!("thumbnail {thumb_key_for_context}"),
                    async move {
                        storage.put_bytes(&thumb_key, thumbnail_jpeg).await?;
                        Ok(())
                    },
                )
                .await?;
                Ok::<EmbeddedFrame, IndexError>(EmbeddedFrame {
                    frame_id,
                    t_episode_sec,
                    embedding,
                })
            }),
    )
    .buffer_unordered(THUMBNAIL_UPLOAD_CONCURRENCY)
    .try_collect()
    .await
}

/// Splits sampled frames into batches of at most `batch_size` (which the caller
/// guarantees is >= 1), preserving order. Each batch is embedded in one
/// provider call.
fn chunk_frames_into_batches(
    sampled_frames: Vec<SampledFrame>,
    batch_size: usize,
) -> Vec<Vec<SampledFrame>> {
    let mut batches: Vec<Vec<SampledFrame>> = Vec::new();
    let mut current_batch: Vec<SampledFrame> = Vec::with_capacity(batch_size);
    for sampled_frame in sampled_frames {
        current_batch.push(sampled_frame);
        if current_batch.len() >= batch_size {
            batches.push(std::mem::replace(
                &mut current_batch,
                Vec::with_capacity(batch_size),
            ));
        }
    }
    if !current_batch.is_empty() {
        batches.push(current_batch);
    }
    batches
}

/// Embeds one batch of frames in a single provider call and returns the
/// per-frame `(frame_id, t_episode_sec, jpeg, embedding)` tuples in the SAME
/// order as the batch — the vectors are matched to their frames positionally,
/// which the provider contract guarantees. The JPEG bytes are carried through
/// for the CALLER to upload as a thumbnail after releasing the embed permit
/// (see [`upload_thumbnails_and_collect_rows`]).
async fn embed_frame_batch(
    provider: &dyn EmbeddingProvider,
    frame_batch: Vec<SampledFrame>,
) -> Result<Vec<EmbeddedFrameWithThumbnail>, IndexError> {
    let batch_len = frame_batch.len();
    let mut frame_ids = Vec::with_capacity(batch_len);
    let mut episode_relative_secs = Vec::with_capacity(batch_len);
    let mut jpeg_images = Vec::with_capacity(batch_len);
    for sampled_frame in frame_batch {
        frame_ids.push(sampled_frame.frame_id);
        episode_relative_secs.push(sampled_frame.t_episode_sec);
        jpeg_images.push(sampled_frame.jpeg);
    }

    let embeddings = provider.embed_images_jpeg(&jpeg_images).await?;
    if embeddings.len() != batch_len {
        return Err(IndexError::Embed(EmbedError::InvalidResponse {
            message: format!(
                "provider returned {} embeddings for a batch of {batch_len} images",
                embeddings.len()
            ),
        }));
    }

    let mut embedded_frames = Vec::with_capacity(batch_len);
    for ((frame_id, t_episode_sec), (jpeg, embedding)) in frame_ids
        .into_iter()
        .zip(episode_relative_secs)
        .zip(jpeg_images.into_iter().zip(embeddings))
    {
        embedded_frames.push(EmbeddedFrameWithThumbnail {
            frame_id,
            t_episode_sec,
            thumbnail_jpeg: jpeg,
            embedding,
        });
    }
    Ok(embedded_frames)
}

/// Blocking: samples `[from_timestamp, to_timestamp)` of `segment_file` into
/// in-memory JPEG frames. Timestamps returned by the sampler are file-relative;
/// they are converted to episode-relative here.
#[allow(clippy::too_many_arguments)]
/// Enforces the already-exists / overwrite contract on `storage`. An overwrite
/// deletes ONLY the pareto-owned keys (`manifest.json`, `consistency.json`,
/// `frames.lance/`, `episodes.lance/`, `episode_metadata.lance/`, `series/`,
/// `assets/`); annotations (`annotations/`) are USER data, not build products,
/// and deliberately survive, as do unrelated keys sharing the location.
///
/// A complete index (its `manifest.json` is present) is refused unless
/// `config.overwrite` is set. When overwriting, cleanup runs whenever ANY
/// pareto-owned entry is present — NOT only when the manifest exists. An
/// aborted build writes the manifest LAST, so it can leave an orphaned
/// `frames.lance` table with no manifest; gating cleanup on the manifest alone
/// would skip that table and the next `create_empty_table` would fail with
/// `TableAlreadyExists`, permanently bricking the dataset.
async fn prepare_index_storage(storage: &Storage, config: &IndexConfig) -> Result<(), IndexError> {
    if !config.overwrite {
        // Only a COMPLETE manifest blocks: an incomplete one is an
        // interrupted build mid-finalize, which the kernel resumes off its
        // durable chunk markers.
        if let Some(manifest_bytes) = storage.get_bytes(MANIFEST_FILE_NAME).await? {
            let manifest = IndexManifest::from_json_bytes(&manifest_bytes)?;
            if manifest.is_complete() {
                return Err(IndexError::AlreadyExists {
                    root: storage.describe(),
                });
            }
        }
        return Ok(());
    }
    if pareto_owned_index_entry_present(storage).await? {
        tracing::info!(
            index = %storage.describe(),
            "overwrite requested; deleting the pareto-owned index keys"
        );
        remove_pareto_owned_index_entries(storage).await?;
    }
    Ok(())
}

/// Whether `storage` holds ANY pareto-owned index entry: the `manifest.json`
/// key, or at least one object under `frames.lance/`, `episodes.lance/`, or
/// `assets/`. Used so an overwrite rebuild cleans an aborted build's orphaned
/// table even when the manifest (written LAST) never landed.
async fn pareto_owned_index_entry_present(storage: &Storage) -> Result<bool, IndexError> {
    if storage.exists(MANIFEST_FILE_NAME).await?
        || storage
            .exists(crate::episode_metadata_table::EPISODE_METADATA_REVISION_FILE_NAME)
            .await?
        || storage.exists(paths::BUILD_CHECKPOINT_FILE_NAME).await?
        || storage.exists(paths::CONSISTENCY_FILE_NAME).await?
    {
        return Ok(true);
    }
    for owned_prefix in [
        format!("{}/", paths::LANCE_TABLE_DIR_NAME),
        format!("{}/", paths::EPISODES_LANCE_TABLE_DIR_NAME),
        format!(
            "{}.lance/",
            crate::episode_metadata_table::EPISODE_METADATA_TABLE
        ),
        format!("{}/", paths::SERIES_DIR_NAME),
        format!("{}/", paths::ASSETS_DIR_NAME),
    ] {
        if !storage.list(&owned_prefix).await?.is_empty() {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Deletes the pareto-owned keys — `manifest.json`, `consistency.json`,
/// `frames.lance/`, `episodes.lance/`, `episode_metadata.lance/`, `series/`, and
/// `assets/` — and NOTHING else, so a rebuild with `overwrite` cannot destroy
/// unrelated keys or the `annotations/` USER data. (`consistency.json` is
/// written by the ingestion caller AFTER the manifest, not by `build_index`
/// itself, but it is pareto-owned and cleaned here.)
async fn remove_pareto_owned_index_entries(storage: &Storage) -> Result<(), IndexError> {
    storage.delete(MANIFEST_FILE_NAME).await?;
    storage
        .delete(crate::episode_metadata_table::EPISODE_METADATA_REVISION_FILE_NAME)
        .await?;
    storage.delete(paths::BUILD_CHECKPOINT_FILE_NAME).await?;
    storage.delete(paths::CONSISTENCY_FILE_NAME).await?;
    storage
        .delete(crate::quarantine::QUARANTINE_FILE_NAME)
        .await?;
    for owned_prefix in [
        format!("{}/", paths::LANCE_TABLE_DIR_NAME),
        format!("{}/", paths::EPISODES_LANCE_TABLE_DIR_NAME),
        format!(
            "{}.lance/",
            crate::episode_metadata_table::EPISODE_METADATA_TABLE
        ),
        format!("{}/", paths::SERIES_DIR_NAME),
        format!("{}/", paths::ASSETS_DIR_NAME),
    ] {
        storage.delete_prefix(&owned_prefix).await?;
    }
    Ok(())
}

/// Resolves the camera selection against the dataset's RGB video keys (matched
/// by KEY, never by position). `None` selects a declared primary camera when
/// present and otherwise every RGB key.
fn resolve_cameras(
    dataset: &Dataset,
    requested_cameras: Option<&[String]>,
) -> Result<Vec<String>, IndexError> {
    match requested_cameras {
        None => {
            let video_keys = dataset.default_video_keys();
            if video_keys.is_empty() {
                return Err(IndexError::InvalidConfig {
                    detail: "dataset declares no video features to index".to_owned(),
                });
            }
            Ok(video_keys)
        }
        Some([]) => Err(IndexError::InvalidConfig {
            detail: "cameras list is empty; use None to index all cameras".to_owned(),
        }),
        Some(cameras) => {
            let mut selected_cameras: Vec<String> = Vec::with_capacity(cameras.len());
            for camera in cameras {
                if !dataset
                    .video_keys()
                    .iter()
                    .any(|video_key| video_key == camera)
                {
                    return Err(IndexError::UnknownCamera {
                        camera: camera.clone(),
                    });
                }
                if selected_cameras.contains(camera) {
                    tracing::warn!(camera, "duplicate camera in config; indexing it once");
                } else {
                    selected_cameras.push(camera.clone());
                }
            }
            Ok(selected_cameras)
        }
    }
}

/// Resolves the episode selection. `None` selects every episode in
/// `episode_index` order; an explicit list is validated and de-duplicated
/// while preserving its order.
fn resolve_episodes<'dataset>(
    dataset: &'dataset Dataset,
    requested_episodes: Option<&[u32]>,
) -> Result<Vec<&'dataset Episode>, IndexError> {
    match requested_episodes {
        None => Ok(dataset.episodes().iter().collect()),
        Some([]) => Err(IndexError::InvalidConfig {
            detail: "episodes list is empty; use None to index all episodes".to_owned(),
        }),
        Some(episode_indices) => {
            let mut selected_episodes: Vec<&Episode> = Vec::with_capacity(episode_indices.len());
            for &episode_index in episode_indices {
                let episode =
                    dataset
                        .episode(episode_index)
                        .ok_or(IndexError::EpisodeNotFound {
                            index: episode_index,
                        })?;
                if selected_episodes
                    .iter()
                    .any(|selected| selected.episode_index == episode_index)
                {
                    tracing::warn!(
                        episode_index,
                        "duplicate episode in config; indexing it once"
                    );
                } else {
                    selected_episodes.push(episode);
                }
            }
            Ok(selected_episodes)
        }
    }
}

/// Applies the optional index-time SAMPLING cap to the resolved episode
/// selection. `None` leaves the selection untouched (index everything selected).
///
/// Each selected episode keeps its DATASET-NATIVE `episode_index` — sampling
/// only drops episodes, never renumbers them — and the sampled subset is
/// returned in native ascending order so the downstream build is deterministic
/// regardless of how the candidates were ordered.
fn apply_episode_sample(
    episodes: Vec<&Episode>,
    episode_sample: Option<EpisodeSampleSpec>,
) -> Vec<&Episode> {
    let Some(spec) = episode_sample else {
        return episodes;
    };
    let candidates: Vec<SampleCandidate> = episodes
        .iter()
        .map(|episode| SampleCandidate {
            episode_index: episode.episode_index,
            task_group_key: episode.task_group_key(),
            length_frames: episode.length_frames,
        })
        .collect();
    let selected_indices: BTreeSet<u32> = select_sampled_episode_indices(&candidates, spec)
        .into_iter()
        .collect();
    let mut sampled_episodes: Vec<&Episode> = episodes
        .into_iter()
        .filter(|episode| selected_indices.contains(&episode.episode_index))
        .collect();
    sampled_episodes.sort_by_key(|episode| episode.episode_index);
    sampled_episodes
}

/// `sum(ceil(segment_duration * sample_fps) + 1)` over every selected
/// (episode, camera) pair — an UPPER-BOUND estimate of the frames the
/// sampler will produce for each half-open `[from, to)` span (ffmpeg's `fps`
/// filter can emit one frame fewer when the span's fractional part is small,
/// so actual totals may fall slightly short of this estimate). The `+ 1` is
/// the literal LAST endpoint frame every pair appends beyond fps sampling.
fn estimate_total_frames(
    episodes: &[&Episode],
    cameras: &[String],
    sample_fps: f64,
) -> Result<u64, IndexError> {
    let mut total_frames: u64 = 0;
    for episode in episodes {
        for camera in cameras {
            let segment = episode.video_segments.get(camera).ok_or_else(|| {
                IndexError::MissingCameraSegment {
                    episode_index: episode.episode_index,
                    camera: camera.clone(),
                }
            })?;
            // +1: the literal last endpoint frame appended beyond fps sampling.
            total_frames = total_frames
                + sampled_frame_count(segment.to_timestamp - segment.from_timestamp, sample_fps)
                + 1;
        }
    }
    Ok(total_frames)
}

/// `ceil(span * fps)` as an upper-bound count; spans and rates are small
/// positive numbers.
fn sampled_frame_count(span_sec: f64, sample_fps: f64) -> u64 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (span_sec * sample_fps).ceil().max(0.0) as u64
    }
}

/// The exact `frames` table schema (documented on [`FRAMES_TABLE`]).
pub(crate) fn frames_table_schema(embedding_dimension: i32) -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("frame_id", DataType::Utf8, false),
        Field::new("episode_index", DataType::Int64, false),
        Field::new("camera", DataType::Utf8, false),
        Field::new("t_sec", DataType::Float32, false),
        Field::new("frame_index", DataType::Int64, false),
        Field::new("task", DataType::Utf8, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                embedding_dimension,
            ),
            true,
        ),
    ]))
}

pub(crate) fn frame_rows_to_record_batch(
    schema: &Arc<Schema>,
    embedding_dimension: i32,
    rows: Vec<FrameRow>,
) -> Result<RecordBatch, IndexError> {
    let row_count = rows.len();
    let mut frame_ids = Vec::with_capacity(row_count);
    let mut episode_indices = Vec::with_capacity(row_count);
    let mut cameras = Vec::with_capacity(row_count);
    let mut t_secs = Vec::with_capacity(row_count);
    let mut frame_indices = Vec::with_capacity(row_count);
    let mut tasks = Vec::with_capacity(row_count);
    let mut vectors: Vec<Option<Vec<Option<f32>>>> = Vec::with_capacity(row_count);
    for row in rows {
        frame_ids.push(row.frame_id);
        episode_indices.push(row.episode_index);
        cameras.push(row.camera);
        t_secs.push(row.t_sec);
        frame_indices.push(row.frame_index);
        tasks.push(row.task);
        vectors.push(Some(row.vector.into_iter().map(Some).collect()));
    }
    RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(frame_ids)),
            Arc::new(Int64Array::from(episode_indices)),
            Arc::new(StringArray::from(cameras)),
            Arc::new(Float32Array::from(t_secs)),
            Arc::new(Int64Array::from(frame_indices)),
            Arc::new(StringArray::from(tasks)),
            Arc::new(
                FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
                    vectors,
                    embedding_dimension,
                ),
            ),
        ],
    )
    .map_err(IndexError::from)
}

fn join_error_to_index_error(join_error: tokio::task::JoinError) -> IndexError {
    IndexError::TaskJoin {
        detail: join_error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use pareto_lerobot::VideoSegment;
    use tokio::sync::Notify;

    use super::*;

    struct ControlledMaterializationState {
        active_count: AtomicUsize,
        maximum_active_count: AtomicUsize,
        started_count: AtomicUsize,
        materialization_started: Notify,
        may_finish: AtomicBool,
        finish_notification: Notify,
    }

    impl ControlledMaterializationState {
        fn new() -> Self {
            Self {
                active_count: AtomicUsize::new(0),
                maximum_active_count: AtomicUsize::new(0),
                started_count: AtomicUsize::new(0),
                materialization_started: Notify::new(),
                may_finish: AtomicBool::new(false),
                finish_notification: Notify::new(),
            }
        }

        async fn wait_for_started_count(&self, expected_count: usize) {
            loop {
                let next_materialization_started = self.materialization_started.notified();
                if self.started_count.load(Ordering::SeqCst) >= expected_count {
                    return;
                }
                next_materialization_started.await;
            }
        }

        fn release_materializations(&self) {
            self.may_finish.store(true, Ordering::SeqCst);
            self.finish_notification.notify_waiters();
        }
    }

    async fn materialize_counted_destination(
        coordinator: &SegmentDownloadCoordinator,
        destination_path: PathBuf,
        state: &ControlledMaterializationState,
    ) -> Result<PathBuf, std::io::Error> {
        let destination_to_create = destination_path.clone();
        coordinator
            .materialize_destination(&destination_path, || async move {
                let active_count = state.active_count.fetch_add(1, Ordering::SeqCst) + 1;
                state
                    .maximum_active_count
                    .fetch_max(active_count, Ordering::SeqCst);
                state.started_count.fetch_add(1, Ordering::SeqCst);
                state.materialization_started.notify_waiters();

                loop {
                    let finish_requested = state.finish_notification.notified();
                    if state.may_finish.load(Ordering::SeqCst) {
                        break;
                    }
                    finish_requested.await;
                }

                std::fs::write(&destination_to_create, b"materialized video")?;
                state.active_count.fetch_sub(1, Ordering::SeqCst);
                Ok(destination_to_create)
            })
            .await
    }

    #[tokio::test]
    async fn segment_download_coordinator_single_flights_one_destination() {
        let temporary_directory = tempfile::tempdir().expect("temporary directory");
        let destination_path = temporary_directory.path().join("shared-video.mp4");
        let coordinator = SegmentDownloadCoordinator::new(2);
        let state = ControlledMaterializationState::new();

        let first_materialization =
            materialize_counted_destination(&coordinator, destination_path.clone(), &state);
        let second_materialization =
            materialize_counted_destination(&coordinator, destination_path.clone(), &state);
        let release_materialization = async {
            state.wait_for_started_count(1).await;
            assert_eq!(state.started_count.load(Ordering::SeqCst), 1);
            state.release_materializations();
        };

        let (first_result, second_result, ()) = tokio::join!(
            first_materialization,
            second_materialization,
            release_materialization
        );
        assert_eq!(
            first_result.expect("first materialization"),
            destination_path
        );
        assert_eq!(
            second_result.expect("single-flight follower"),
            destination_path
        );
        assert_eq!(state.started_count.load(Ordering::SeqCst), 1);
        assert_eq!(state.maximum_active_count.load(Ordering::SeqCst), 1);
        assert_eq!(
            std::fs::read(&destination_path).expect("read materialized destination"),
            b"materialized video"
        );
    }

    #[tokio::test]
    async fn segment_download_coordinator_bounds_distinct_destinations() {
        let temporary_directory = tempfile::tempdir().expect("temporary directory");
        let destination_paths = [
            temporary_directory.path().join("video-a.mp4"),
            temporary_directory.path().join("video-b.mp4"),
            temporary_directory.path().join("video-c.mp4"),
        ];
        let coordinator = SegmentDownloadCoordinator::new(2);
        let state = ControlledMaterializationState::new();

        let materializations = destination_paths.clone().map(|destination_path| {
            materialize_counted_destination(&coordinator, destination_path, &state)
        });
        let [
            first_materialization,
            second_materialization,
            third_materialization,
        ] = materializations;
        let release_materializations = async {
            state.wait_for_started_count(2).await;
            assert_eq!(
                state.started_count.load(Ordering::SeqCst),
                2,
                "the third distinct destination must wait for a download permit"
            );
            state.release_materializations();
        };

        let (first_result, second_result, third_result, ()) = tokio::join!(
            first_materialization,
            second_materialization,
            third_materialization,
            release_materializations
        );
        first_result.expect("first destination");
        second_result.expect("second destination");
        third_result.expect("third destination");
        assert_eq!(state.started_count.load(Ordering::SeqCst), 3);
        assert_eq!(state.maximum_active_count.load(Ordering::SeqCst), 2);
        for destination_path in destination_paths {
            assert!(destination_path.exists());
        }
    }

    #[tokio::test]
    async fn configured_gpu_decode_health_failure_is_terminal() {
        assert!(
            matches!(
                initialize_gpu_decode_client(None).await,
                Err(IndexError::InvalidConfig { detail }) if detail.contains("PARETO_GPU_DECODE_URL")
            ),
            "an unconfigured sidecar must fail the build at startup"
        );

        let unused_listener = std::net::TcpListener::bind("127.0.0.1:0")
            .expect("reserve a local port for the unreachable-sidecar test");
        let unused_address = unused_listener.local_addr().expect("reserved address");
        drop(unused_listener);
        let gpu_decode_config = GpuDecodeConfig::new(format!("http://{unused_address}"), 1)
            .expect("valid unreachable sidecar URL");

        assert!(matches!(
            initialize_gpu_decode_client(Some(&gpu_decode_config)).await,
            Err(IndexError::GpuDecode { .. })
        ));
    }

    #[test]
    fn sampled_frame_ids_preserve_decode_order_and_keep_the_trailing_frame_last() {
        let frame_samples = vec![
            pareto_media::FrameSample {
                t_sec: 0.0,
                jpeg: vec![1],
            },
            pareto_media::FrameSample {
                t_sec: 1.0,
                jpeg: vec![2],
            },
            // The endpoint label can precede the final regular sample for a
            // very short/high-sample-rate clip. It remains the final ordinal.
            pareto_media::FrameSample {
                t_sec: 0.5,
                jpeg: vec![3],
            },
        ];

        let sampled_frames = assign_sampled_frame_ids(frame_samples, 7, "observation.images.up");

        assert_eq!(
            sampled_frames
                .iter()
                .map(|frame| frame.t_episode_sec)
                .collect::<Vec<_>>(),
            vec![0.0, 1.0, 0.5]
        );
        assert_eq!(sampled_frames[0].jpeg, vec![1]);
        assert_eq!(sampled_frames[1].jpeg, vec![2]);
        assert_eq!(sampled_frames[2].jpeg, vec![3]);
        assert_eq!(
            sampled_frames
                .iter()
                .map(|frame| frame.frame_id.as_str())
                .collect::<Vec<_>>(),
            vec![
                "ep00007-observation-images-up-00000",
                "ep00007-observation-images-up-00001",
                "ep00007-observation-images-up-00002",
            ]
        );
    }

    #[test]
    fn ingest_preview_selection_keeps_only_the_native_source_rung() {
        assert_eq!(
            select_native_preview_rungs(&[1080, 360, 720, 1080, 2160], 1080),
            vec![1080],
            "downscale, upscale, and duplicate requests must not become ingest artifacts"
        );
        assert!(
            select_native_preview_rungs(&[360, 720, 1080], 2160).is_empty(),
            "a configured ladder without the source height has no native rung"
        );
    }

    #[test]
    fn sampled_frame_count_matches_the_media_half_open_contract() {
        // ceil(span * fps): [0, 8) at 1 fps -> 8 frames, [0, 7.97) -> 8 frames.
        assert_eq!(sampled_frame_count(8.0, 1.0), 8);
        assert_eq!(sampled_frame_count(7.966_666, 1.0), 8);
        assert_eq!(sampled_frame_count(0.5, 1.0), 1);
        assert_eq!(sampled_frame_count(2.0, 2.5), 5);
        assert_eq!(sampled_frame_count(0.0, 1.0), 0);
    }

    #[test]
    fn frames_table_schema_has_the_documented_columns_in_order() {
        let schema = frames_table_schema(1408);
        let column_names: Vec<&str> = schema
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .collect();
        assert_eq!(
            column_names,
            [
                "frame_id",
                "episode_index",
                "camera",
                "t_sec",
                "frame_index",
                "task",
                "vector"
            ]
        );
        assert_eq!(
            schema.field(6).data_type(),
            &DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 1408)
        );
    }

    #[test]
    fn episode_task_column_value_joins_all_tasks_so_substring_filters_match_any() {
        let mut episode = episode_with_cameras(0, &[]);
        episode.tasks = vec!["b".to_owned(), "a".to_owned()];
        let joined_tasks = episode_task_column_value(&episode);
        assert_eq!(joined_tasks, "b\na");
        // `task_contains` is a case-insensitive substring match against this
        // column value, so the non-first task must be reachable.
        assert!(joined_tasks.to_lowercase().contains('a'));
    }

    #[test]
    fn episode_task_column_value_is_empty_for_an_episode_without_tasks() {
        let mut episode = episode_with_cameras(0, &[]);
        episode.tasks.clear();
        assert_eq!(episode_task_column_value(&episode), "");
    }

    fn video_segment() -> VideoSegment {
        VideoSegment {
            file: Path::new("/dev/null").to_path_buf(),
            chunk_index: 0,
            file_index: 0,
            from_timestamp: 0.0,
            to_timestamp: 1.0,
        }
    }

    fn episode_with_cameras(episode_index: u32, cameras: &[&str]) -> Episode {
        let video_segments = cameras
            .iter()
            .map(|camera| ((*camera).to_owned(), video_segment()))
            .collect();
        Episode {
            episode_index,
            length_frames: 300,
            tasks: vec!["pick the brick".to_owned()],
            video_segments,
            dataset_from_index: 0,
            dataset_to_index: 300,
            data_chunk_index: 0,
            data_file_index: 0,
            annotation: None,
        }
    }

    fn test_frame_row(episode_index: u32) -> FrameRow {
        FrameRow {
            frame_id: format!("frame-{episode_index}"),
            episode_index: i64::from(episode_index),
            camera: "observation.images.up".to_owned(),
            t_sec: 0.0,
            frame_index: 0,
            task: "test".to_owned(),
            vector: vec![1.0, 0.0],
        }
    }

    #[tokio::test]
    async fn quarantined_episode_rows_are_purged_and_late_rows_dropped() {
        let scratch_dir = tempfile::tempdir().expect("tempdir");
        let storage = Storage::open_local_for_tests(scratch_dir.path());
        let connection = connect_lance(&storage).await.expect("connect lance");
        let schema = frames_table_schema(2);
        let table = connection
            .create_empty_table(FRAMES_TABLE, schema.clone())
            .execute()
            .await
            .expect("create frames table");
        let progress = |_: IndexProgress| {};
        let (sender, receiver) = mpsc::channel::<FrameWriterMessage>(16);
        let writer_future = run_frame_writer(
            FrameRowWriter {
                table: table.clone(),
                schema: Arc::clone(&schema),
                embedding_dimension: 2,
                frames_total_estimate: 3,
                progress: &progress,
                pending_rows: Vec::new(),
                frames_done: 0,
                quarantined_episode_indices: BTreeSet::new(),
            },
            receiver,
        );
        let driver = async {
            sender
                .send(FrameWriterMessage::Row(test_frame_row(0)))
                .await
                .expect("send episode-0 row");
            sender
                .send(FrameWriterMessage::Row(test_frame_row(1)))
                .await
                .expect("send episode-1 row");
            // Commit both rows so episode 0 is DURABLE before the purge.
            let (acknowledgement, acknowledged) = tokio::sync::oneshot::channel();
            sender
                .send(FrameWriterMessage::Flush { acknowledgement })
                .await
                .expect("send flush");
            acknowledged
                .await
                .expect("flush acknowledged")
                .expect("flush succeeded");
            sender
                .send(FrameWriterMessage::QuarantineEpisode { episode_index: 0 })
                .await
                .expect("send quarantine");
            // A row from an in-flight pair of the quarantined episode arriving
            // AFTER the purge must be dropped, never re-committed.
            sender
                .send(FrameWriterMessage::Row(test_frame_row(0)))
                .await
                .expect("send late episode-0 row");
            sender
                .send(FrameWriterMessage::Finish)
                .await
                .expect("send finish");
        };
        let (writer_result, ()) = tokio::join!(writer_future, driver);
        writer_result.expect("writer completes");

        assert_eq!(
            table
                .count_rows(Some("episode_index = 0".to_owned()))
                .await
                .expect("count quarantined rows"),
            0,
            "quarantined episode rows must be purged from the table"
        );
        assert_eq!(
            table.count_rows(None).await.expect("count all rows"),
            1,
            "the healthy episode's row survives"
        );
    }

    #[test]
    fn build_episode_meta_records_tasks_length_fps_and_the_episodes_indexed_cameras() {
        let episode_up_only = episode_with_cameras(0, &["observation.images.up"]);
        let episode_both = episode_with_cameras(
            1,
            &[
                "observation.images.up",
                "observation.images.side",
                "observation.depth.up",
            ],
        );
        let episodes = vec![&episode_up_only, &episode_both];
        // Both cameras are indexed, but episode 0 only has an `up` segment.
        let cameras = vec![
            "observation.images.up".to_owned(),
            "observation.images.side".to_owned(),
        ];
        // The dataset declares one depth camera; only episode 1 has a segment.
        let depth_cameras = vec!["observation.depth.up".to_owned()];

        // Episode 1's `up` camera got two rungs; the map is threaded through so
        // the sidecar records the ladder.
        let mut renditions_by_episode: BTreeMap<u32, BTreeMap<String, Vec<PreviewRendition>>> =
            BTreeMap::new();
        renditions_by_episode.insert(
            1,
            BTreeMap::from([(
                "observation.images.up".to_owned(),
                vec![
                    PreviewRendition {
                        height: 360,
                        codec: PreviewCodec::H264,
                        rel_path: "previews/ep00001-observation-images-up-360p.mp4".to_owned(),
                    },
                    PreviewRendition {
                        height: 720,
                        codec: PreviewCodec::Av1,
                        rel_path: "previews/ep00001-observation-images-up-720p.mp4".to_owned(),
                    },
                ],
            )]),
        );

        let representative_preview_frames_by_episode = BTreeMap::new();
        let sidecar = build_episode_meta(
            &episodes,
            &cameras,
            &depth_cameras,
            30.0,
            &renditions_by_episode,
            &representative_preview_frames_by_episode,
        );

        assert!((sidecar.fps - 30.0).abs() < f64::EPSILON);
        assert_eq!(sidecar.episodes.len(), 2);

        let episode_0 = &sidecar.episodes[0];
        assert_eq!(episode_0.episode_index, 0);
        assert_eq!(episode_0.tasks, ["pick the brick".to_owned()]);
        assert_eq!(episode_0.length_frames, 300);
        assert_eq!(
            episode_0.cameras,
            ["observation.images.up".to_owned()],
            "an episode's sidecar cameras are the indexed cameras it actually has a segment for"
        );
        assert!(
            episode_0.preview_renditions.is_empty(),
            "episode 0 had no renditions recorded in the map"
        );
        assert!(
            episode_0.depth_cameras.is_empty(),
            "episode 0 has no depth segment"
        );

        let episode_1 = &sidecar.episodes[1];
        assert_eq!(
            episode_1.cameras, cameras,
            "episode 1 has both indexed cameras"
        );
        assert_eq!(
            episode_1.depth_cameras, depth_cameras,
            "depth cameras are recorded separately, never mixed into the indexed list"
        );
        assert_eq!(
            episode_1
                .renditions_for("observation.images.up")
                .iter()
                .map(|rendition| rendition.height)
                .collect::<Vec<_>>(),
            vec![360, 720],
            "the sidecar records episode 1's up-camera rendition ladder"
        );
    }

    #[test]
    fn apply_episode_sample_without_a_spec_keeps_every_selected_episode() {
        let episode_a = episode_with_cameras(0, &["observation.images.up"]);
        let episode_b = episode_with_cameras(2, &["observation.images.up"]);
        let episode_c = episode_with_cameras(5, &["observation.images.up"]);
        let selected = vec![&episode_a, &episode_b, &episode_c];

        let sampled = apply_episode_sample(selected, None);
        let indices: Vec<u32> = sampled
            .iter()
            .map(|episode| episode.episode_index)
            .collect();
        assert_eq!(indices, vec![0, 2, 5], "no spec must index everything");
    }

    #[test]
    fn apply_episode_sample_caps_and_preserves_native_indices() {
        // Native, non-contiguous indices (an exported subset). Cap to 2 uniform:
        // positions 0 and 2 -> native indices 10 and 30, NOT renumbered to 0..N.
        let episode_10 = episode_with_cameras(10, &["observation.images.up"]);
        let episode_20 = episode_with_cameras(20, &["observation.images.up"]);
        let episode_30 = episode_with_cameras(30, &["observation.images.up"]);
        let episode_40 = episode_with_cameras(40, &["observation.images.up"]);
        let selected = vec![&episode_10, &episode_20, &episode_30, &episode_40];

        let spec =
            crate::sample::EpisodeSampleSpec::new(2, crate::sample::EpisodeSampleStrategy::Uniform)
                .expect("spec");
        let sampled = apply_episode_sample(selected, Some(spec));
        let indices: Vec<u32> = sampled
            .iter()
            .map(|episode| episode.episode_index)
            .collect();
        assert_eq!(
            indices,
            vec![10, 30],
            "sampling drops episodes but keeps the dataset-native episode_index values"
        );
    }

    #[tokio::test]
    async fn prepare_index_storage_overwrite_deletes_only_pareto_owned_keys() {
        let scratch_dir = tempfile::tempdir().expect("tempdir");
        let storage = Storage::open_local_for_tests(scratch_dir.path());
        storage
            .put_bytes(MANIFEST_FILE_NAME, b"{}".to_vec())
            .await
            .expect("stale manifest");
        storage
            .put_bytes("frames.lance/data.lance", b"x".to_vec())
            .await
            .expect("stale frames table");
        storage
            .put_bytes("episodes.lance/data.lance", b"y".to_vec())
            .await
            .expect("stale episodes table");
        storage
            .put_bytes("series/ep00000.json", b"{}".to_vec())
            .await
            .expect("stale series");
        storage
            .put_bytes(paths::BUILD_CHECKPOINT_FILE_NAME, b"{}".to_vec())
            .await
            .expect("stale build checkpoint");
        storage
            .put_bytes("annotations/ann-1.json", b"{}".to_vec())
            .await
            .expect("annotation");
        storage
            .put_bytes("assets/thumbs/stale.jpg", b"stale".to_vec())
            .await
            .expect("stale thumb");
        storage
            .put_bytes("keep.txt", b"unrelated user data".to_vec())
            .await
            .expect("unrelated file");

        let mut config = IndexConfig::new();
        config.overwrite = true;
        prepare_index_storage(&storage, &config)
            .await
            .expect("overwrite must succeed");

        assert_eq!(
            storage
                .get_bytes("keep.txt")
                .await
                .expect("get keep.txt")
                .as_deref(),
            Some(b"unrelated user data".as_slice())
        );
        assert!(!storage.exists(MANIFEST_FILE_NAME).await.expect("manifest"));
        assert!(
            !storage
                .exists("frames.lance/data.lance")
                .await
                .expect("frames")
        );
        assert!(
            !storage
                .exists("episodes.lance/data.lance")
                .await
                .expect("episodes")
        );
        assert!(
            storage
                .exists("annotations/ann-1.json")
                .await
                .expect("annotation"),
            "annotations are user data, not build products; overwrite must keep them"
        );
        assert!(
            !storage
                .exists("assets/thumbs/stale.jpg")
                .await
                .expect("thumb"),
            "stale assets must be wiped"
        );
        assert!(
            !storage.exists("series/ep00000.json").await.expect("series"),
            "stale viewer series must be wiped"
        );
        assert!(
            !storage
                .exists(paths::BUILD_CHECKPOINT_FILE_NAME)
                .await
                .expect("build checkpoint"),
            "stale build checkpoint must be wiped"
        );
    }

    #[tokio::test]
    async fn prepare_index_storage_overwrite_cleans_an_orphaned_table_with_no_manifest() {
        // Reproduces the aborted-build regression: the manifest is written LAST,
        // so a build that fails partway leaves a frames.lance table with NO
        // manifest.json. Gating cleanup on the manifest alone (the pre-fix
        // behavior) skips the orphaned table, and the next create_empty_table
        // fails with TableAlreadyExists, permanently bricking the dataset.
        let scratch_dir = tempfile::tempdir().expect("tempdir");
        let storage = Storage::open_local_for_tests(scratch_dir.path());
        assert!(
            !storage.exists(MANIFEST_FILE_NAME).await.expect("manifest"),
            "the regression scenario has no manifest"
        );
        storage
            .put_bytes("frames.lance/data/data.lance", b"x".to_vec())
            .await
            .expect("orphaned frames table");
        storage
            .put_bytes("assets/thumbs/orphan.jpg", b"stale".to_vec())
            .await
            .expect("orphaned thumb");
        storage
            .put_bytes("annotations/ann-1.json", b"{}".to_vec())
            .await
            .expect("annotation");
        storage
            .put_bytes("keep.txt", b"unrelated user data".to_vec())
            .await
            .expect("unrelated file");

        let mut config = IndexConfig::new();
        config.overwrite = true;
        prepare_index_storage(&storage, &config)
            .await
            .expect("overwrite must clean an orphaned table even without a manifest");

        assert!(
            !storage
                .exists("frames.lance/data/data.lance")
                .await
                .expect("frames"),
            "the orphaned frames.lance table must be wiped so create_empty_table can succeed"
        );
        assert!(
            !storage
                .exists("assets/thumbs/orphan.jpg")
                .await
                .expect("thumb"),
            "stale assets must be wiped"
        );
        assert!(
            storage
                .exists("annotations/ann-1.json")
                .await
                .expect("annotation"),
            "annotations are user data; overwrite must keep them"
        );
        assert_eq!(
            storage
                .get_bytes("keep.txt")
                .await
                .expect("get keep.txt")
                .as_deref(),
            Some(b"unrelated user data".as_slice()),
            "overwrite must never delete keys pareto does not own"
        );
    }

    fn manifest_bytes(complete: bool) -> Vec<u8> {
        let publication_state = if complete {
            IndexPublicationState::Complete
        } else {
            IndexPublicationState::Checkpoint {
                target_total_episodes: 1,
            }
        };
        serde_json::to_vec(&IndexManifest {
            version: SUPPORTED_MANIFEST_VERSION,
            dataset_root: PathBuf::from("/datasets/test"),
            embedding_model_id: "mock".to_owned(),
            embedding_dimension: 4,
            sample_fps: 1.0,
            frame_max_dim: 512,
            preview_height: 480,
            cameras_indexed: vec!["cam".to_owned()],
            total_episodes: 1,
            total_frames_indexed: 1,
            created_at_unix_secs: 0,
            publication_state,
        })
        .expect("serialize the test manifest")
    }

    #[tokio::test]
    async fn prepare_index_storage_without_overwrite_refuses_a_complete_index_only() {
        let scratch_dir = tempfile::tempdir().expect("tempdir");
        let storage = Storage::open_local_for_tests(scratch_dir.path());
        storage
            .put_bytes(MANIFEST_FILE_NAME, manifest_bytes(true))
            .await
            .expect("existing complete manifest");
        storage
            .put_bytes("keep.txt", b"unrelated user data".to_vec())
            .await
            .expect("unrelated file");

        let config = IndexConfig::new();
        let refusal = prepare_index_storage(&storage, &config)
            .await
            .expect_err("a complete index must refuse without overwrite");
        assert!(matches!(refusal, IndexError::AlreadyExists { .. }));
        assert!(storage.exists(MANIFEST_FILE_NAME).await.expect("manifest"));
        assert!(storage.exists("keep.txt").await.expect("keep.txt"));

        // An INCOMPLETE manifest is an interrupted build mid-finalize; the
        // kernel resumes it off its chunk markers, so preparation proceeds.
        storage
            .put_bytes(MANIFEST_FILE_NAME, manifest_bytes(false))
            .await
            .expect("interrupted manifest");
        prepare_index_storage(&storage, &config)
            .await
            .expect("an interrupted build resumes without overwrite");
        assert!(
            storage.exists(MANIFEST_FILE_NAME).await.expect("manifest"),
            "resume preparation deletes nothing"
        );
    }

    #[test]
    fn frame_rows_convert_to_a_record_batch() {
        let schema = frames_table_schema(4);
        let rows = vec![FrameRow {
            frame_id: "ep00000-cam-00000".to_owned(),
            episode_index: 0,
            camera: "cam".to_owned(),
            t_sec: 0.0,
            frame_index: 0,
            task: "pick".to_owned(),
            vector: vec![0.5, 0.5, 0.5, 0.5],
        }];
        let batch = frame_rows_to_record_batch(&schema, 4, rows).unwrap();
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(batch.num_columns(), 7);
    }
}
