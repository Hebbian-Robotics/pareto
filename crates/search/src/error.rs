/// Errors returned by [`crate::search`].
#[derive(Debug, thiserror::Error)]
pub enum SearchError {
    /// The index was built with a different embedding model than the given
    /// provider; mixing embedding spaces is refused.
    #[error(
        "index was built with embedding model {index_model:?} but the provider is \
         {provider_model:?}; refusing to mix embedding spaces"
    )]
    ModelMismatch {
        index_model: String,
        provider_model: String,
    },

    /// The provider's vector dimension does not match the index manifest.
    #[error("embedding dimension mismatch: index expects {expected}, provider produced {got}")]
    DimensionMismatch { expected: usize, got: usize },

    /// Embedding the query text failed.
    #[error("embedding provider error: {0}")]
    Embed(#[from] pareto_embed::EmbedError),

    /// The query string was empty (or whitespace only).
    #[error("search query is empty")]
    EmptyQuery,

    /// A search parameter failed its boundary check before any work started
    /// (e.g. a non-finite `min_score`).
    #[error("invalid search parameter: {detail}")]
    InvalidParameter { detail: String },

    /// An operational failure callers cannot recover from locally.
    #[error(transparent)]
    Internal(anyhow::Error),
}

impl From<lancedb::Error> for SearchError {
    fn from(error: lancedb::Error) -> Self {
        Self::Internal(anyhow::Error::new(error).context("querying the search index"))
    }
}
