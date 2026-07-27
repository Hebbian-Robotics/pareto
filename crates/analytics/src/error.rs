use pareto_index::IndexError;

/// Errors returned by the pareto analytics functions.
#[derive(Debug, thiserror::Error)]
pub enum AnalyticsError {
    /// Two embedding sources use different models; mixing embedding spaces is
    /// refused. When an index meets a provider, `left_model` is the index's
    /// manifest model and `right_model` is the provider's; when two indexes
    /// meet, they are the `left`/`against` (or `left`/`right`) arguments in
    /// order.
    #[error(
        "embedding model mismatch: left is {left_model:?}, right is {right_model:?}; \
         refusing to mix embedding spaces"
    )]
    ModelMismatch {
        left_model: String,
        right_model: String,
    },

    /// An embedding provider returned a vector whose length disagrees with its
    /// declared dimension.
    #[error("embedding dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },

    /// The requested episode has no row in the episode embeddings table.
    #[error("episode {episode_index} not found in the episode embeddings")]
    EpisodeNotFound { episode_index: u32 },

    /// The episodes table exists but holds no pooled vectors (the underlying
    /// frames table is empty); there is nothing to analyze.
    #[error("episode embeddings are unavailable: the index holds no pooled episode vectors")]
    EpisodeEmbeddingsUnavailable,

    /// Per-episode consistency detail was requested but the episode's
    /// downsampled state/action series is absent from the index AND no raw
    /// dataset was available to fall back to (an index built before the viewer
    /// series existed, or not yet backfilled, on a dataset-free deployment).
    #[error(
        "episode {episode_index} has no state/action series in the index and no raw dataset \
         to fall back to; backfill the index series first"
    )]
    EpisodeSeriesUnavailable { episode_index: u32 },

    /// An argument failed its boundary check before any work started.
    #[error("invalid argument: {detail}")]
    InvalidArgument { detail: String },

    /// The dataset exceeds the guard for the O(n^2) pairwise scans.
    #[error(
        "dataset has {count} episodes, above the maximum of {max} supported by the \
         brute-force O(n^2) pairwise scan"
    )]
    TooManyEpisodes { count: usize, max: usize },

    /// Embedding a probe text failed.
    #[error("embedding provider error: {0}")]
    Embed(#[from] pareto_embed::EmbedError),

    /// An operational failure callers cannot recover from locally.
    #[error(transparent)]
    Internal(anyhow::Error),
}

impl AnalyticsError {
    pub(crate) fn internal(error: anyhow::Error) -> Self {
        Self::Internal(error)
    }

    pub(crate) fn from_join_error(join_error: tokio::task::JoinError) -> Self {
        Self::Internal(anyhow::Error::new(join_error).context("analytics background task failed"))
    }
}

impl From<IndexError> for AnalyticsError {
    fn from(error: IndexError) -> Self {
        Self::Internal(anyhow::Error::new(error).context("reading or materializing index data"))
    }
}

impl From<lancedb::Error> for AnalyticsError {
    fn from(error: lancedb::Error) -> Self {
        Self::Internal(anyhow::Error::new(error).context("querying analytics index data"))
    }
}
