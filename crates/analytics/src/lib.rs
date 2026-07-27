//! Analytics over pareto indexes: episode-level similarity, duplicate
//! detection, and text-probe coverage.
//!
//! Every entry point takes an [`pareto_index::OpenedIndex`] and lazily calls
//! [`pareto_index::ensure_episode_embeddings`], so analytics work on any
//! index — including ones built before episode embeddings existed (the table
//! is backfilled on first use).
//!
//! # Model marriage
//!
//! An index is married to its embedding model. Whenever two indexes (or an
//! index and an [`pareto_embed::EmbeddingProvider`]) meet, their model ids
//! must match; mixing embedding spaces is refused with
//! [`AnalyticsError::ModelMismatch`].
//!
//! # Scores
//!
//! All scores are cosine similarities in `[-1, 1]`. Stored vectors are unit
//! length (see the `pareto-index` normalization and pooling contracts), so
//! `LanceDB`'s squared-L2 `_distance` converts as `cosine = 1 - d^2 / 2`,
//! clamped against float error.

mod consistency;
mod contact_sheet;
mod coverage;
mod duplicates;
mod episode_selection;
mod error;
mod pooled;
mod similar;
mod threshold;
mod variance_heatmap;

pub use consistency::{
    ConsistencyMetric, ConsistencyParams, ConsistencyReport, ConsistencySegment,
    EpisodeConsistency, EpisodeConsistencyDetail, EpisodeEndpointDeviation, dataset_consistency,
    dataset_consistency_cached, dataset_consistency_in_selection, episode_consistency_detail,
    refresh_consistency_sidecar,
};
pub use contact_sheet::{
    CameraEndpointFrames, EndpointContactSheet, EpisodeEndpointFrames, endpoint_contact_sheet,
    endpoint_contact_sheet_in_selection,
};
pub use coverage::{CoverageProbes, CoverageRelativeThreshold, ProbeCoverage, probe_coverage};
pub use duplicates::find_duplicate_episodes_in_selection;
pub use duplicates::{DuplicateEpisodeIndices, DuplicateGroup, find_duplicate_episodes};
pub use episode_selection::EpisodeSelection;
pub use error::AnalyticsError;
pub use similar::{EpisodeNeighbor, similar_episodes, similar_episodes_in_selection};
pub use threshold::SimilarityThreshold;
pub use variance_heatmap::{ActionVarianceHeatmap, TaskGroupVariance};
