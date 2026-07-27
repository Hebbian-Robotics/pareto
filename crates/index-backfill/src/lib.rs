//! Backfill and migration operations for existing pareto indexes.

pub mod backfill;
pub mod preview_backfill;
pub mod registry;

pub use pareto_index_core::{
    EPISODES_TABLE, EpisodeMeta, FRAMES_TABLE, IndexError, OpenedIndex, RepresentativePreviewFrame,
    config, episode_meta, error, manifest, opened, paths, series, vector_index,
};
pub use pareto_index_ingest::{episodes, ordering, preview_artifact, preview_frames, publish, rrd};

pub use backfill::{
    BackfillOutcome, BackfillSpec, EpisodeBackfillScope, PreviewBackfillOutcome,
    RrdBackfillOutcome, execute_backfill,
};
pub use preview_backfill::{
    PreviewBackfillReport, PreviewBackfillSettings, PreviewBackfillStatus,
    backfill_episode_previews, backfill_episodes_previews, backfill_previews,
};
pub use registry::{
    CANONICAL_ELABORATIONS, CanonicalElaboration, ElaborationConcurrency, ElaborationKind,
    ElaborationScope, backfill_request_for_elaboration, backfill_spec_from_request,
    dataset_wide_backfill_spec,
};
pub use pareto_index_ingest::{
    EpisodeOrder, ORDERING_K_NEIGHBORS, OrderingMethod, OrderingSidecar,
    PARETO_CLUSTER_URL_ENV_VAR, read_episode_ordering,
};
