use std::time::Duration;

/// Errors returned by embedding providers.
#[derive(Debug, thiserror::Error)]
pub enum EmbedError {
    /// Authentication or authorization failed (missing credentials, expired
    /// token, insufficient OAuth scopes). The message is actionable.
    #[error("embedding provider authentication failed: {message}")]
    Auth { message: String },

    /// An API error response (HTTP non-2xx). `retry_after` carries a parsed
    /// delta-seconds `Retry-After` header when the service sent one, used to
    /// pace retries; `None` otherwise. Whether the status is retried at all is
    /// decided by the provider's retry classification, not this type.
    #[error("embedding API returned HTTP {status}: {message}")]
    Api {
        status: u16,
        message: String,
        retry_after: Option<Duration>,
    },

    /// The API returned an embedding whose length does not match the model's
    /// declared dimension.
    #[error("embedding dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },

    /// A transport-level HTTP failure (connect, TLS, timeout, body read).
    #[error("HTTP transport error while calling the embedding API: {0}")]
    Http(#[from] reqwest::Error),

    /// The API returned 2xx but the body was unparseable or incomplete.
    #[error("embedding API returned an unparseable or incomplete response: {message}")]
    InvalidResponse { message: String },

    /// Invalid provider configuration (bad env vars, empty project id, ...).
    #[error("invalid embedding provider configuration: {message}")]
    Config { message: String },
}
