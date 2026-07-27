//! Storage layout, opened-index access, and shared types for pareto indexes.

pub mod annotations;
pub mod clip_sampling_contract;
pub mod config;
pub mod episode_meta;
pub mod episode_metadata_table;
pub mod error;
pub mod gpu_services;
pub mod manifest;
pub mod opened;
pub mod paths;
pub mod progress;
pub mod sample;
pub mod series;
pub mod vector_index;
pub mod vector_math;

pub use annotations::{
    Annotation, AnnotationKey, AnnotationRemoval, AnnotationStore, CURATION_FLAG_ANNOTATION_KEY,
    EpisodeCurationFlag, EpisodeCurationFlagAssignment, EpisodeCurationFlagUpdate,
    current_episode_curation_flags,
};
pub use config::{
    DEFAULT_GPU_DECODE_CONCURRENCY, ExistingIndexPolicy, GpuDecodeConfig, IndexConfig,
    ValidatedIndexConfig,
};
pub use episode_meta::{
    DatasetEpisodeAverages, EpisodeMeta, IndexEpisodeMeta, PreviewCodec, PreviewRendition,
    RepresentativePreviewFrame, card_preview_rendition,
};
pub use episode_metadata_table::{
    EPISODE_METADATA_REVISION_FILE_NAME, EPISODE_METADATA_TABLE, EpisodeMetadataTableEpisode,
    episode_metadata_key, episode_metadata_record_batch, episode_metadata_table_schema,
    load_episode_metadata_table, load_episode_metadata_table_episode,
    load_episode_metadata_table_episodes, merge_episode_metadata_table_rows,
    synchronize_episode_metadata_revision,
};
pub use error::{GpuDecodeFailureKind, IndexError};
pub use gpu_services::{
    GPU_DECODE_CONCURRENCY_ENV_VAR, GPU_DECODE_URL_ENV_VAR, gpu_service_configs_from_env,
    resolve_gpu_service_configs,
};
pub use manifest::{IndexManifest, IndexPublicationState, SUPPORTED_MANIFEST_VERSION};
pub use opened::{OpenedIndex, connect_lance, connect_lance_read_modify_write};
pub use progress::IndexProgress;
pub use sample::{EpisodeSampleSpec, EpisodeSampleStrategy};
pub use series::EpisodeSeries;
pub use vector_index::{
    MIN_ROWS_FOR_VECTOR_INDEX, VectorIndexStatus, build_index, has_vector_index, warm_vector_index,
};
pub use vector_math::{cosine_from_squared_l2_distance, l2_normalize, unit_cosine};

/// Name of the `LanceDB` table holding one row per sampled frame.
pub const FRAMES_TABLE: &str = "frames";

/// Name of the `LanceDB` table holding pooled episode-level vectors.
pub const EPISODES_TABLE: &str = "episodes";
