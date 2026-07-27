//! Compatibility facade for pareto index foundations, ingest, and backfills.

pub use pareto_index_backfill::{
    BackfillOutcome, BackfillSpec, CANONICAL_ELABORATIONS, CanonicalElaboration,
    ElaborationConcurrency, ElaborationKind, ElaborationScope, EpisodeBackfillScope, EpisodeOrder,
    ORDERING_K_NEIGHBORS, OrderingMethod, OrderingSidecar, PreviewBackfillOutcome,
    PreviewBackfillReport, PreviewBackfillSettings, PreviewBackfillStatus, RrdBackfillOutcome,
    PARETO_CLUSTER_URL_ENV_VAR, backfill_episode_previews, backfill_episodes_previews,
    backfill_previews, backfill_request_for_elaboration, backfill_spec_from_request,
    dataset_wide_backfill_spec, execute_backfill, read_episode_ordering,
};
pub use pareto_index_core::paths::EPISODE_ORDERING_FILE_NAME;
pub use pareto_index_core::{
    Annotation, AnnotationKey, AnnotationRemoval, AnnotationStore, CURATION_FLAG_ANNOTATION_KEY,
    DEFAULT_GPU_DECODE_CONCURRENCY, DatasetEpisodeAverages, EPISODE_METADATA_REVISION_FILE_NAME,
    EPISODE_METADATA_TABLE, EPISODES_TABLE, EpisodeCurationFlag, EpisodeCurationFlagAssignment,
    EpisodeCurationFlagUpdate, EpisodeMeta, EpisodeSampleSpec, EpisodeSampleStrategy,
    EpisodeSeries, FRAMES_TABLE, GPU_DECODE_CONCURRENCY_ENV_VAR, GPU_DECODE_URL_ENV_VAR,
    GpuDecodeConfig, GpuDecodeFailureKind, IndexConfig, IndexEpisodeMeta, IndexError,
    IndexManifest, IndexProgress, IndexPublicationState, MIN_ROWS_FOR_VECTOR_INDEX, OpenedIndex,
    PreviewCodec, PreviewRendition, RepresentativePreviewFrame, SUPPORTED_MANIFEST_VERSION,
    ValidatedIndexConfig, VectorIndexStatus, card_preview_rendition, connect_lance,
    cosine_from_squared_l2_distance, current_episode_curation_flags, episode_metadata_record_batch,
    gpu_service_configs_from_env, has_vector_index, l2_normalize, resolve_gpu_service_configs,
    unit_cosine, warm_vector_index,
};
pub use pareto_index_ingest::{
    ACTIVE_POINTER_FILE_NAME, ALL_CAMERAS_POOLED_ROW, ActiveBuildPointer, ActiveBuildSnapshot,
    BUILD_PLAN_FILE_NAME, BUILD_PLAN_VERSION, BuildPlan, CHUNK_MARKER_VERSION, CameraScope,
    ChunkMarker, DEFAULT_TARGET_CHUNK_EPISODES, EmbedChunkRequest, EpisodeChunk,
    EpisodeEmbeddingsStatus, GcCandidate, GcDecision, GcDirectory, IndexGcOutcome, IndexReport,
    IngestBuildIdentity, IngestHash, MediaVideoSegmentWriter, PlanIngestBuildRequest,
    RRD_EXPORT_CMD_ENV_VAR, RRD_EXPORT_ENV_VAR, RrdBackfillReport, RrdBackfillStatus,
    RrdExportEnvironmentSetting, RrdExportSettings, StagedBuildPlan, VerifiedChunkSet,
    backfill_episode_rrd, backfill_rrds, build_dir_for_ingest_hash, build_dir_for_nanos,
    build_index, canonical_ingest_hash, chunk_attempt_prefix, chunk_marker_key,
    chunk_ranges_for_chunk_count, embed_chunk, ensure_episode_embeddings, finalize_build,
    freeze_build_plan, partition_episode_chunks, plan_index_gc, plan_ingest_build, publish_build,
    read_active_pointer, read_active_snapshot, read_build_plan, read_chunk_markers,
    representative_preview_frames_by_episode, resolve_active_build_storage, run_index_gc,
    verify_chunk_markers, write_chunk_marker,
};
