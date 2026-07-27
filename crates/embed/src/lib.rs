//! Embedding provider abstraction for pareto.
//!
//! [`EmbeddingProvider`] is the trait consumed by the indexing and search
//! pipelines. [`SigLip2Embedder`] implements it against a self-hosted SigLIP 2
//! service (vLLM or the CPU ONNX service; model id +
//! dimension resolved from the service's `/health` at startup, with real
//! batched image embedding for GPU throughput). [`MockEmbedder`] produces
//! deterministic vectors for tests and offline development.
//!
//! An index is married to its embedding model: consumers must persist
//! [`EmbeddingProvider::model_id`] and refuse to mix vectors across models.

mod error;
mod hashing;
mod mock;
mod retry;
mod siglip;

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use moka::future::Cache;

pub use error::EmbedError;
pub use mock::MockEmbedder;
pub use siglip::{
    DEFAULT_SIGLIP_DIMENSION, DEFAULT_SIGLIP_MODEL, DEFAULT_SIGLIP_REVISION,
    DEFAULT_SIGLIP_TEXT_MAX_TOKEN_LENGTH, SigLip2Config, SigLip2Embedder,
};

/// Env var selecting the provider (`siglip` | `mock`).
pub const PROVIDER_ENV_VAR: &str = "PARETO_EMBED_PROVIDER";
/// Env var holding the base URL of the self-hosted SigLIP service.
pub const SIGLIP_URL_ENV_VAR: &str = "PARETO_SIGLIP_URL";
/// Env var overriding the SigLIP per-request image batch cap (default 32).
pub const SIGLIP_MAX_BATCH_ENV_VAR: &str = "PARETO_SIGLIP_MAX_BATCH";
/// Env var overriding the SigLIP request timeout in seconds (default 60).
pub const SIGLIP_TIMEOUT_SECS_ENV_VAR: &str = "PARETO_SIGLIP_TIMEOUT_SECS";

/// A hosted (or mock) embedding model mapping JPEG images and English text
/// into one shared vector space.
#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    /// Stable identifier of the embedding model (e.g.
    /// `siglip/<model>`). Recorded in index manifests;
    /// indexes built with a different `model_id` must be refused.
    fn model_id(&self) -> &str;

    /// Length of the vectors this provider returns.
    fn dimension(&self) -> usize;

    /// Largest number of images the provider embeds in ONE backend call.
    ///
    /// Batching is only a throughput win for GPU-backed providers; the default
    /// of 1 makes the [`Self::embed_images_jpeg`] default a plain per-image
    /// loop, preserving the single-request behavior of the mock provider. The
    /// indexing pipeline groups frames into batches of this size
    /// and runs several batches concurrently.
    fn max_batch_size(&self) -> usize {
        1
    }

    /// Embeds one JPEG-encoded image.
    ///
    /// # Errors
    /// Returns [`EmbedError`] on auth failures, API errors, rate-limit
    /// exhaustion, or a response vector whose length is not [`Self::dimension`].
    async fn embed_image_jpeg(&self, jpeg_bytes: &[u8]) -> Result<Vec<f32>, EmbedError>;

    /// Embeds a batch of JPEG images, returning one vector per input IN THE
    /// SAME ORDER as `jpeg_images`.
    ///
    /// The default implementation loops [`Self::embed_image_jpeg`] so
    /// single-request providers keep working unchanged. Batch-capable providers
    /// (e.g. [`SigLip2Embedder`]) OVERRIDE this to issue one backend call per
    /// [`Self::max_batch_size`] chunk — the GPU-throughput win.
    ///
    /// # Errors
    /// Returns [`EmbedError`] on auth failures, API errors, rate-limit
    /// exhaustion, or any response vector whose length is not
    /// [`Self::dimension`].
    async fn embed_images_jpeg(
        &self,
        jpeg_images: &[Vec<u8>],
    ) -> Result<Vec<Vec<f32>>, EmbedError> {
        let mut embeddings = Vec::with_capacity(jpeg_images.len());
        for jpeg_bytes in jpeg_images {
            embeddings.push(self.embed_image_jpeg(jpeg_bytes).await?);
        }
        Ok(embeddings)
    }

    /// Embeds a text string (English; models may silently truncate long
    /// input).
    ///
    /// # Errors
    /// Returns [`EmbedError`] on auth failures, API errors, rate-limit
    /// exhaustion, or a response vector whose length is not [`Self::dimension`].
    async fn embed_text(&self, text: &str) -> Result<Vec<f32>, EmbedError>;
}

/// Completed deterministic text embeddings retained briefly within one
/// provider instance. The cache cannot cross a model change because the
/// wrapped provider (and therefore its model identity) is immutable for the
/// wrapper's lifetime. Image embeddings and failures are never cached.
const TEXT_EMBEDDING_CACHE_TTL: Duration = Duration::from_secs(30);
const TEXT_EMBEDDING_CACHE_MAX_ENTRIES: u64 = 256;

#[derive(Clone, Hash, PartialEq, Eq)]
struct TextEmbeddingCacheKey {
    model_id: String,
    exact_text: String,
}

struct CachedTextEmbeddingProvider {
    provider: Arc<dyn EmbeddingProvider>,
    completed_text_embeddings: Cache<TextEmbeddingCacheKey, Arc<Vec<f32>>>,
}

impl CachedTextEmbeddingProvider {
    fn new(provider: Arc<dyn EmbeddingProvider>) -> Self {
        Self {
            provider,
            completed_text_embeddings: Cache::builder()
                .max_capacity(TEXT_EMBEDDING_CACHE_MAX_ENTRIES)
                .time_to_live(TEXT_EMBEDDING_CACHE_TTL)
                .build(),
        }
    }
}

#[async_trait]
impl EmbeddingProvider for CachedTextEmbeddingProvider {
    fn model_id(&self) -> &str {
        self.provider.model_id()
    }

    fn dimension(&self) -> usize {
        self.provider.dimension()
    }

    fn max_batch_size(&self) -> usize {
        self.provider.max_batch_size()
    }

    async fn embed_image_jpeg(&self, jpeg_bytes: &[u8]) -> Result<Vec<f32>, EmbedError> {
        self.provider.embed_image_jpeg(jpeg_bytes).await
    }

    async fn embed_images_jpeg(
        &self,
        jpeg_images: &[Vec<u8>],
    ) -> Result<Vec<Vec<f32>>, EmbedError> {
        self.provider.embed_images_jpeg(jpeg_images).await
    }

    async fn embed_text(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        let cache_key = TextEmbeddingCacheKey {
            model_id: self.provider.model_id().to_owned(),
            exact_text: text.to_owned(),
        };
        if let Some(cached_embedding) = self.completed_text_embeddings.get(&cache_key).await {
            return Ok(cached_embedding.as_ref().clone());
        }

        let embedding = self.provider.embed_text(text).await?;
        self.completed_text_embeddings
            .insert(cache_key, Arc::new(embedding.clone()))
            .await;
        Ok(embedding)
    }
}

fn with_text_embedding_cache(provider: Arc<dyn EmbeddingProvider>) -> Arc<dyn EmbeddingProvider> {
    Arc::new(CachedTextEmbeddingProvider::new(provider))
}

/// Which embedding provider a given environment selects, resolved WITHOUT
/// constructing one (construction may fail or hit the network).
///
/// This is the single statement of the selection rule: both
/// [`provider_from_env`] and callers that only want to REPORT the selection
/// (the CLI's `capabilities` output) go through
/// [`provider_selection_from_env_values`], so the two can never drift.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmbeddingProviderSelection {
    /// The self-hosted SigLIP service.
    SigLip,
    /// The in-process deterministic mock.
    Mock,
    /// An explicit but unrecognized (or retired, e.g. `vertex`) value;
    /// preserved so the error message can name it. An explicit unknown value
    /// is a hard error rather than a silent fallback so typos surface
    /// immediately.
    Unsupported {
        /// The value as the operator wrote it.
        raw_value: String,
    },
}

impl EmbeddingProviderSelection {
    /// The stable lowercase name this selection reports as.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SigLip => "siglip",
            Self::Mock => "mock",
            Self::Unsupported { .. } => "unknown",
        }
    }
}

impl std::fmt::Display for EmbeddingProviderSelection {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Resolves the documented selection from raw environment values: an explicit
/// [`PROVIDER_ENV_VAR`] (`siglip` | `mock`, case- and whitespace-insensitive)
/// wins; otherwise `siglip` when [`SIGLIP_URL_ENV_VAR`] is set, else `mock` (so
/// nothing breaks locally/offline).
///
/// Taking the values as arguments rather than reading the process environment
/// keeps this a pure function the callers can test and the CLI can call with
/// its own already-read values.
#[must_use]
pub fn provider_selection_from_env_values(
    provider_env: Option<&str>,
    siglip_url_env: Option<&str>,
) -> EmbeddingProviderSelection {
    match provider_env
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        Some(explicit_value) => match explicit_value.to_ascii_lowercase().as_str() {
            "siglip" => EmbeddingProviderSelection::SigLip,
            "mock" => EmbeddingProviderSelection::Mock,
            _ => EmbeddingProviderSelection::Unsupported {
                raw_value: explicit_value.to_owned(),
            },
        },
        None => {
            if siglip_url_env.is_some_and(|siglip_url| !siglip_url.trim().is_empty()) {
                EmbeddingProviderSelection::SigLip
            } else {
                EmbeddingProviderSelection::Mock
            }
        }
    }
}

/// Builds an [`EmbeddingProvider`] from environment variables.
///
/// Selection: [`PROVIDER_ENV_VAR`] (`siglip` | `mock`) wins; when unset,
/// defaults to `siglip` if [`SIGLIP_URL_ENV_VAR`] is set, otherwise `mock` (so
/// nothing breaks locally/offline). An explicit but unrecognized value (e.g.
/// the retired `vertex`) is a configuration error. The SigLIP provider
/// reads [`SIGLIP_URL_ENV_VAR`], [`SIGLIP_MAX_BATCH_ENV_VAR`], and
/// [`SIGLIP_TIMEOUT_SECS_ENV_VAR`]. Text uses `OpenAI` `/v1/embeddings`; images
/// use Cohere `/v2/embed`. The provider resolves its model id + dimension from
/// the service's `/health` here (so an unreachable service fails now, not at
/// the first embed).
///
/// This is `async` because the SigLIP provider performs its `/health` handshake
/// during construction; the mock branch completes synchronously.
///
/// # Errors
/// Returns [`EmbedError::Config`] when [`PROVIDER_ENV_VAR`] holds an
/// unrecognized value, when `siglip` is selected without [`SIGLIP_URL_ENV_VAR`],
/// or when the SigLIP service is unreachable.
pub async fn provider_from_env() -> Result<Arc<dyn EmbeddingProvider>, EmbedError> {
    let selection = provider_selection_from_env_values(
        read_nonempty_env_var(PROVIDER_ENV_VAR).as_deref(),
        read_nonempty_env_var(SIGLIP_URL_ENV_VAR).as_deref(),
    );
    let provider: Arc<dyn EmbeddingProvider> = match selection {
        EmbeddingProviderSelection::SigLip => siglip_provider_from_env().await,
        EmbeddingProviderSelection::Mock => {
            Ok(Arc::new(MockEmbedder::new()) as Arc<dyn EmbeddingProvider>)
        }
        EmbeddingProviderSelection::Unsupported { raw_value } => Err(EmbedError::Config {
            message: format!(
                "{PROVIDER_ENV_VAR} value {raw_value:?} is not a supported embedding \
                 provider (expected `siglip` or `mock`)"
            ),
        }),
    }?;
    Ok(with_text_embedding_cache(provider))
}

async fn siglip_provider_from_env() -> Result<Arc<dyn EmbeddingProvider>, EmbedError> {
    let base_url = read_nonempty_env_var(SIGLIP_URL_ENV_VAR).ok_or_else(|| EmbedError::Config {
        message: format!(
            "{SIGLIP_URL_ENV_VAR} must be set to use the siglip embedding provider \
             (e.g. http://siglip:8000)"
        ),
    })?;
    let max_batch_size = match read_nonempty_env_var(SIGLIP_MAX_BATCH_ENV_VAR) {
        Some(raw_batch_value) => raw_batch_value
            .parse::<usize>()
            .ok()
            .filter(|batch_size| *batch_size > 0)
            .ok_or_else(|| EmbedError::Config {
                message: format!(
                    "{SIGLIP_MAX_BATCH_ENV_VAR} must be a positive integer, \
                         got {raw_batch_value:?}"
                ),
            })?,
        None => siglip::DEFAULT_MAX_BATCH_SIZE,
    };
    let request_timeout = match read_nonempty_env_var(SIGLIP_TIMEOUT_SECS_ENV_VAR) {
        Some(raw_timeout_value) => {
            let timeout_secs = raw_timeout_value
                .parse::<u64>()
                .ok()
                .filter(|seconds| *seconds > 0)
                .ok_or_else(|| EmbedError::Config {
                    message: format!(
                        "{SIGLIP_TIMEOUT_SECS_ENV_VAR} must be a positive integer number of \
                         seconds, got {raw_timeout_value:?}"
                    ),
                })?;
            std::time::Duration::from_secs(timeout_secs)
        }
        None => siglip::DEFAULT_REQUEST_TIMEOUT,
    };
    let siglip_config = SigLip2Config {
        base_url,
        request_timeout,
        max_batch_size,
    };
    Ok(Arc::new(SigLip2Embedder::new(siglip_config).await?))
}

fn read_nonempty_env_var(variable_name: &str) -> Option<String> {
    std::env::var(variable_name)
        .ok()
        .map(|raw_value| raw_value.trim().to_string())
        .filter(|trimmed_value| !trimmed_value.is_empty())
}

#[cfg(test)]
mod tests {
    use super::{EmbeddingProviderSelection, provider_selection_from_env_values};

    #[test]
    fn an_explicit_provider_wins_over_the_siglip_url_and_ignores_case_and_padding() {
        assert_eq!(
            provider_selection_from_env_values(Some("mock"), Some("http://siglip:8000")),
            EmbeddingProviderSelection::Mock
        );
        assert_eq!(
            provider_selection_from_env_values(Some(" SigLIP "), None),
            EmbeddingProviderSelection::SigLip
        );
    }

    #[test]
    fn without_an_explicit_provider_a_siglip_url_selects_siglip_and_nothing_selects_mock() {
        assert_eq!(
            provider_selection_from_env_values(None, Some("http://siglip:8000")),
            EmbeddingProviderSelection::SigLip
        );
        assert_eq!(
            provider_selection_from_env_values(None, None),
            EmbeddingProviderSelection::Mock
        );
        // A blank value on either side counts as unset.
        assert_eq!(
            provider_selection_from_env_values(Some("  "), Some("   ")),
            EmbeddingProviderSelection::Mock
        );
    }

    #[test]
    fn an_unrecognized_provider_is_unsupported_and_keeps_the_raw_value_for_the_message() {
        // The retired `vertex` is the case that motivated naming the value.
        assert_eq!(
            provider_selection_from_env_values(Some("vertex"), Some("http://siglip:8000")),
            EmbeddingProviderSelection::Unsupported {
                raw_value: "vertex".to_owned()
            }
        );
        assert_eq!(
            provider_selection_from_env_values(Some("openai"), None).as_str(),
            "unknown"
        );
    }
}
