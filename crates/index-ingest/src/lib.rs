//! Index construction and ingest artifact generation.

pub mod build;
mod cluster_service;
pub mod episodes;
pub mod export_writer;
pub mod finalize;
pub mod gc;
pub mod gpu_decode;
pub mod ordering;
pub mod preview_artifact;
pub mod preview_frames;
pub mod publish;
pub mod quarantine;
mod resilient_service_client;
pub mod rrd;
pub mod staged;
mod step_limits;

pub use pareto_index_core::{
    EPISODES_TABLE, EpisodeMeta, FRAMES_TABLE, IndexError, OpenedIndex, RepresentativePreviewFrame,
    clip_sampling_contract, config, episode_meta, episode_metadata_table, error, manifest, opened,
    paths, progress, sample, series,
};

pub use build::{
    EmbedChunkRequest, IndexReport, PlanIngestBuildRequest, StagedBuildPlan, build_index,
    embed_chunk, plan_ingest_build,
};
pub use episodes::{
    ALL_CAMERAS_POOLED_ROW, CameraScope, EpisodeEmbeddingsStatus, ensure_episode_embeddings,
};
pub use export_writer::MediaVideoSegmentWriter;
pub use finalize::{
    BUILD_PLAN_FILE_NAME, BUILD_PLAN_VERSION, BuildPlan, CHUNK_MARKER_VERSION, ChunkMarker,
    VerifiedChunkSet, chunk_attempt_prefix, chunk_marker_key, finalize_build, freeze_build_plan,
    read_build_plan, read_chunk_markers, verify_chunk_markers, write_chunk_marker,
};
pub use gc::{GcCandidate, GcDecision, GcDirectory, IndexGcOutcome, plan_index_gc, run_index_gc};
pub use gpu_decode::{DEFAULT_GPU_DECODE_CONCURRENCY, GpuDecodeConfig};
pub use ordering::{
    EpisodeOrder, ORDERING_K_NEIGHBORS, OrderingMethod, OrderingSidecar,
    PARETO_CLUSTER_URL_ENV_VAR, read_episode_ordering,
};
pub use preview_frames::representative_preview_frames_by_episode;
pub use publish::{
    ACTIVE_POINTER_FILE_NAME, ActiveBuildPointer, ActiveBuildSnapshot, build_dir_for_nanos,
    publish_build, read_active_pointer, read_active_snapshot, resolve_active_build_storage,
};
pub use rrd::{
    RRD_EXPORT_CMD_ENV_VAR, RRD_EXPORT_ENV_VAR, RrdBackfillReport, RrdBackfillStatus,
    RrdExportEnvironmentSetting, RrdExportSettings, backfill_episode_rrd, backfill_rrds,
};
pub use staged::{
    DEFAULT_TARGET_CHUNK_EPISODES, EpisodeChunk, IngestBuildIdentity, IngestHash,
    build_dir_for_ingest_hash, canonical_ingest_hash, chunk_ranges_for_chunk_count,
    partition_episode_chunks,
};
