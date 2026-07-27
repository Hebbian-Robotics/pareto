//! Self-hosted SigLIP 2 embedding provider.
//!
//! [`SigLip2Embedder`] talks to a self-hosted SigLIP 2 service. GPU ingestion
//! uses established provider contracts for both modalities:
//! - `GET /health` -> `{"status":"ok","model_id":<str>,"dim":<int>,"device":...}`
//! - `POST /v1/embeddings` -> an OpenAI-compatible base64 embedding response
//! - `POST /v2/embed` -> a Cohere-compatible float image embedding response
//!
//! The model id and embedding dimension are resolved from `/health` at
//! construction, never hardcoded, so the same code serves any SigLIP variant
//! the service is configured with. The service already returns L2-normalized
//! vectors; this crate does not re-normalize here (the indexing and search
//! pipelines normalize defensively downstream), it only validates the returned
//! dimension.

mod wire;

#[cfg(test)]
mod tests;

use std::time::Duration;

use async_trait::async_trait;
use backon::{ConstantBuilder, ExponentialBuilder, Retryable as _};
use base64::Engine as _;

use crate::EmbeddingProvider;
use crate::error::EmbedError;
use crate::retry::{adjust_retry_delay_for_server_hint, parse_retry_after_header};

use pareto_http_client_utils::summarize_error_response_body;
use wire::{
    CohereEmbeddingRequest, CohereEmbeddingType, HealthResponse, OpenAiEmbeddingEncodingFormat,
    OpenAiEmbeddingInput, OpenAiEmbeddingRequest, OpenAiModelsResponse, VllmTokenizeRequest,
    VllmTokenizeResponse, decode_cohere_float_embeddings, decode_openai_base64_embeddings,
};

include!(concat!(env!("OUT_DIR"), "/siglip_model_manifest.rs"));
/// Default per-request image batch cap. Batching is the GPU-throughput win, so
/// this is the number of images sent to the service in one `/v2/embed`
/// call; the embedder chunks larger inputs to this size.
pub(crate) const DEFAULT_MAX_BATCH_SIZE: usize = 32;
/// Default end-to-end request timeout for embed calls.
pub(crate) const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_mins(1);

const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// A freshly-booted worker can construct this provider while the SigLIP service
/// is still loading its model. Rather than fail (which crash-loops the worker),
/// the `/health` handshake is retried on this interval up to
/// [`STARTUP_HEALTH_MAX_RETRIES`] times so the worker waits for the service to
/// come up.
const STARTUP_HEALTH_RETRY_INTERVAL: Duration = Duration::from_secs(5);
/// 60 retries × 5s interval ≈ the 5-minute startup wait budget.
const STARTUP_HEALTH_MAX_RETRIES: usize = 60;
/// Model ids recorded in an index are prefixed by their provider so an index is
/// married to `siglip/<model>` and never confused with `mock/...`.
const MODEL_ID_PREFIX: &str = "siglip";

/// A malicious/broken Retry-After header must not park an ingest for hours.
const MAX_HONORED_RETRY_AFTER: Duration = Duration::from_mins(1);

/// The retry schedule for one embed call. Ingest and interactive search embed
/// through the same service but want very different behavior, so each caller
/// picks a plan rather than sharing one aggressive policy.
struct RetryPlan {
    /// Extra attempts after the first (backon `with_max_times`).
    max_retries: usize,
    min_delay: Duration,
    max_delay: Duration,
}

impl RetryPlan {
    fn backoff(&self) -> ExponentialBuilder {
        ExponentialBuilder::default()
            .with_min_delay(self.min_delay)
            .with_max_delay(self.max_delay)
            .with_max_times(self.max_retries)
            .with_jitter()
    }
}

/// Ingest embeds thousands of frames across a multi-hour job; a transient blip
/// (autoscale gap, rate-limit burst) must not kill the build, so retry
/// generously and honor `Retry-After`.
const INGEST_RETRY_PLAN: RetryPlan = RetryPlan {
    max_retries: 4,
    min_delay: Duration::from_millis(500),
    max_delay: Duration::from_secs(30),
};

/// Interactive search embeds one query with a user waiting; fail fast after a
/// single quick retry rather than stalling the request for a dead service.
const SEARCH_RETRY_PLAN: RetryPlan = RetryPlan {
    max_retries: 1,
    min_delay: Duration::from_millis(250),
    max_delay: Duration::from_secs(1),
};

/// Configuration for [`SigLip2Embedder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SigLip2Config {
    /// Base URL of the SigLIP service (e.g. `http://siglip:8000`). Trailing
    /// slashes are trimmed. Sourced from `PARETO_SIGLIP_URL`.
    pub base_url: String,
    /// End-to-end timeout for each embed request.
    pub request_timeout: Duration,
    /// Largest number of images sent to the service in one `/v2/embed`
    /// call; larger batches are chunked to this size.
    pub max_batch_size: usize,
}

impl Default for SigLip2Config {
    fn default() -> Self {
        Self {
            base_url: String::new(),
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            max_batch_size: DEFAULT_MAX_BATCH_SIZE,
        }
    }
}

#[derive(Debug)]
enum TextInputPreparation {
    RawText,
    VllmTokenIds { tokenize_endpoint_url: String },
}

struct ResolvedServiceMetadata {
    request_model_id: String,
    index_model_id: String,
    revision: String,
    dimension: usize,
    text_input_preparation: TextInputPreparation,
}

/// [`EmbeddingProvider`] backed by a self-hosted SigLIP 2 service. The model id
/// and dimension are resolved from `/health` at construction; batched image
/// embedding maps onto the service's batch endpoint for GPU throughput.
#[derive(Debug)]
pub struct SigLip2Embedder {
    http_client: reqwest::Client,
    image_endpoint_url: String,
    text_endpoint_url: String,
    service_model_id: String,
    text_input_preparation: TextInputPreparation,
    /// `siglip/<model_id from /health>`.
    model_id: String,
    dimension: usize,
    max_batch_size: usize,
}

impl SigLip2Embedder {
    /// Creates an embedder and resolves the model id + dimension from the
    /// service's `/health` endpoint. An unreachable or misconfigured service
    /// surfaces as [`EmbedError::Config`] here, at construction, rather than at
    /// the first embed call.
    ///
    /// # Errors
    /// - [`EmbedError::Config`] for an empty base URL, a zero `max_batch_size`,
    ///   an unreachable service, or a `/health` response that is not a valid,
    ///   positive-dimension health payload
    /// - [`EmbedError::Http`] if the HTTP client cannot be constructed
    pub async fn new(config: SigLip2Config) -> Result<Self, EmbedError> {
        let base_url = config.base_url.trim().trim_end_matches('/');
        if base_url.is_empty() {
            return Err(EmbedError::Config {
                message: "SigLip2Config.base_url must not be empty (set PARETO_SIGLIP_URL to the \
                          SigLIP service base URL, e.g. http://siglip:8000)"
                    .to_string(),
            });
        }
        if config.max_batch_size == 0 {
            return Err(EmbedError::Config {
                message: "SigLip2Config.max_batch_size must be greater than zero".to_string(),
            });
        }
        let http_client = reqwest::Client::builder()
            .connect_timeout(HTTP_CONNECT_TIMEOUT)
            .timeout(config.request_timeout)
            .build()?;

        let health_url = format!("{base_url}/health");
        let service_metadata = (|| fetch_service_metadata(&http_client, base_url))
            .retry(
                ConstantBuilder::default()
                    .with_delay(STARTUP_HEALTH_RETRY_INTERVAL)
                    .with_max_times(STARTUP_HEALTH_MAX_RETRIES),
            )
            .notify(|handshake_error, _| {
                tracing::warn!(
                    health_url,
                    error = %handshake_error,
                    "SigLIP /health handshake not ready; retrying (service may still be \
                     loading its model)"
                );
            })
            .await?;
        tracing::info!(
            model_id = %service_metadata.request_model_id,
            revision = %service_metadata.revision,
            dim = service_metadata.dimension,
            "resolved SigLIP embedding service contract"
        );
        Ok(Self {
            http_client,
            image_endpoint_url: format!("{base_url}/v2/embed"),
            text_endpoint_url: format!("{base_url}/v1/embeddings"),
            service_model_id: service_metadata.request_model_id,
            text_input_preparation: service_metadata.text_input_preparation,
            model_id: format!("{MODEL_ID_PREFIX}/{}", service_metadata.index_model_id),
            dimension: service_metadata.dimension,
            max_batch_size: config.max_batch_size,
        })
    }

    async fn request_openai_text_embedding(
        &self,
        endpoint_url: &str,
        service_model_id: &str,
        text: &str,
    ) -> Result<Vec<f32>, EmbedError> {
        let input = match &self.text_input_preparation {
            TextInputPreparation::RawText => OpenAiEmbeddingInput::Text(text),
            TextInputPreparation::VllmTokenIds {
                tokenize_endpoint_url,
            } => OpenAiEmbeddingInput::TokenIds(
                self.request_vllm_token_ids(tokenize_endpoint_url, service_model_id, text)
                    .await?,
            ),
        };
        let request_body = OpenAiEmbeddingRequest {
            input,
            model: service_model_id,
            encoding_format: OpenAiEmbeddingEncodingFormat::Base64,
            dimensions: self.dimension,
        };
        let attempt_embed = || {
            self.execute_openai_text_embed_attempt(endpoint_url, service_model_id, &request_body)
        };
        let mut embeddings = attempt_embed
            .retry(SEARCH_RETRY_PLAN.backoff())
            .when(embed_error_is_retryable)
            .notify(|embed_error, delay| {
                tracing::warn!(error = %embed_error, delay = ?delay, "retrying OpenAI-compatible SigLIP text embed request");
            })
            .await?;
        embeddings.pop().ok_or_else(|| EmbedError::InvalidResponse {
            message: "OpenAI-compatible SigLIP service returned no text embedding".to_owned(),
        })
    }

    async fn request_vllm_token_ids(
        &self,
        tokenize_endpoint_url: &str,
        service_model_id: &str,
        text: &str,
    ) -> Result<Vec<u32>, EmbedError> {
        let request_body = VllmTokenizeRequest {
            model: service_model_id,
            prompt: text,
        };
        let attempt_tokenize = || async {
            let request_builder = self
                .http_client
                .post(tokenize_endpoint_url)
                .json(&request_body);
            let response = request_builder.send().await?;
            let status_code = response.status().as_u16();
            let retry_after = parse_retry_after_header(response.headers());
            let response_body = response.bytes().await?;
            if !(200..300).contains(&status_code) {
                return Err(EmbedError::Api {
                    status: status_code,
                    message: summarize_error_response_body(&String::from_utf8_lossy(
                        &response_body,
                    )),
                    retry_after,
                });
            }
            let tokenization_response: VllmTokenizeResponse =
                serde_json::from_slice(&response_body).map_err(|parse_error| {
                    EmbedError::InvalidResponse {
                        message: format!(
                            "failed to parse vLLM tokenize response JSON: {parse_error}"
                        ),
                    }
                })?;
            Ok(fixed_length_vllm_token_ids(tokenization_response.tokens))
        };
        attempt_tokenize
            .retry(SEARCH_RETRY_PLAN.backoff())
            .when(embed_error_is_retryable)
            .notify(|embed_error, delay| {
                tracing::warn!(error = %embed_error, delay = ?delay, "retrying vLLM tokenization request");
            })
            .await
    }

    async fn request_cohere_image_embeddings(
        &self,
        endpoint_url: &str,
        service_model_id: &str,
        jpeg_images: &[Vec<u8>],
    ) -> Result<Vec<Vec<f32>>, EmbedError> {
        let images = jpeg_images
            .iter()
            .map(|jpeg_bytes| {
                format!(
                    "data:image/jpeg;base64,{}",
                    base64::engine::general_purpose::STANDARD.encode(jpeg_bytes)
                )
            })
            .collect();
        let request_body = CohereEmbeddingRequest {
            model: service_model_id,
            images,
            embedding_types: [CohereEmbeddingType::Float],
        };
        let attempt_embed = || async {
            let request_builder = self.http_client.post(endpoint_url).json(&request_body);
            let response = request_builder.send().await?;
            let status_code = response.status().as_u16();
            let retry_after = parse_retry_after_header(response.headers());
            let response_body = response.bytes().await?;
            if !(200..300).contains(&status_code) {
                return Err(EmbedError::Api {
                    status: status_code,
                    message: summarize_error_response_body(&String::from_utf8_lossy(
                        &response_body,
                    )),
                    retry_after,
                });
            }
            decode_cohere_float_embeddings(&response_body, jpeg_images.len(), self.dimension)
                .map_err(|message| EmbedError::InvalidResponse { message })
        };
        attempt_embed
            .retry(INGEST_RETRY_PLAN.backoff())
            .when(embed_error_is_retryable)
            .adjust(|embed_error, scheduled_backoff_delay| {
                adjust_retry_delay_for_server_hint(
                    embed_error_retry_after(embed_error),
                    scheduled_backoff_delay,
                    MAX_HONORED_RETRY_AFTER,
                )
            })
            .notify(|embed_error, delay| {
                tracing::warn!(error = %embed_error, delay = ?delay, "retrying Cohere-compatible SigLIP image embed request");
            })
            .await
    }

    async fn execute_openai_text_embed_attempt(
        &self,
        endpoint_url: &str,
        service_model_id: &str,
        request_body: &OpenAiEmbeddingRequest<'_>,
    ) -> Result<Vec<Vec<f32>>, EmbedError> {
        let request_builder = self.http_client.post(endpoint_url).json(request_body);
        let response = request_builder.send().await?;
        let status_code = response.status().as_u16();
        let retry_after = parse_retry_after_header(response.headers());
        let response_body = response.bytes().await?;
        if !(200..300).contains(&status_code) {
            return Err(EmbedError::Api {
                status: status_code,
                message: summarize_error_response_body(&String::from_utf8_lossy(&response_body)),
                retry_after,
            });
        }
        decode_openai_base64_embeddings(&response_body, service_model_id, 1, self.dimension)
            .map_err(|message| EmbedError::InvalidResponse { message })
    }
}

fn fixed_length_vllm_token_ids(mut token_ids: Vec<u32>) -> Vec<u32> {
    if token_ids.len() > DEFAULT_SIGLIP_TEXT_MAX_TOKEN_LENGTH {
        let end_of_text_token_id = token_ids
            .pop()
            .expect("a token sequence longer than the maximum cannot be empty");
        token_ids.truncate(DEFAULT_SIGLIP_TEXT_MAX_TOKEN_LENGTH - 1);
        token_ids.push(end_of_text_token_id);
    }
    token_ids.resize(
        DEFAULT_SIGLIP_TEXT_MAX_TOKEN_LENGTH,
        DEFAULT_SIGLIP_TEXT_PAD_TOKEN_ID,
    );
    token_ids
}

/// Retryable errors: transport failures and the transient HTTP statuses
/// (request timeout, rate limit, and 5xx). Every other error — client errors,
/// auth, malformed responses, dimension mismatches — is fatal and never
/// retried.
fn embed_error_is_retryable(embed_error: &EmbedError) -> bool {
    match embed_error {
        EmbedError::Http(_) => true,
        EmbedError::Api { status, .. } => matches!(status, 408 | 429 | 500 | 502 | 503 | 504),
        _ => false,
    }
}

/// The delta-seconds `Retry-After` the service sent with an API error, if any.
fn embed_error_retry_after(embed_error: &EmbedError) -> Option<Duration> {
    match embed_error {
        EmbedError::Api { retry_after, .. } => *retry_after,
        _ => None,
    }
}

#[async_trait]
impl EmbeddingProvider for SigLip2Embedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn max_batch_size(&self) -> usize {
        self.max_batch_size
    }

    async fn embed_image_jpeg(&self, jpeg_bytes: &[u8]) -> Result<Vec<f32>, EmbedError> {
        // Single wraps bulk (one batch-of-one call), so validation and the wire
        // shape live in exactly one place.
        let jpeg_batch = [jpeg_bytes.to_vec()];
        let mut embeddings = self.embed_images_jpeg(&jpeg_batch).await?;
        embeddings.pop().ok_or_else(|| EmbedError::InvalidResponse {
            message: "SigLIP returned no embedding for a single image".to_string(),
        })
    }

    async fn embed_images_jpeg(
        &self,
        jpeg_images: &[Vec<u8>],
    ) -> Result<Vec<Vec<f32>>, EmbedError> {
        if jpeg_images.is_empty() {
            return Ok(Vec::new());
        }
        let mut all_embeddings = Vec::with_capacity(jpeg_images.len());
        // One POST per max_batch_size chunk: the GPU processes each chunk in a
        // single forward pass. Order is preserved within and across chunks.
        for image_chunk in jpeg_images.chunks(self.max_batch_size) {
            let chunk_embeddings = self
                .request_cohere_image_embeddings(
                    &self.image_endpoint_url,
                    &self.service_model_id,
                    image_chunk,
                )
                .await?;
            all_embeddings.extend(chunk_embeddings);
        }
        Ok(all_embeddings)
    }

    async fn embed_text(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        self.request_openai_text_embedding(&self.text_endpoint_url, &self.service_model_id, text)
            .await
    }
}

/// Resolves either the CPU service's detailed health contract or a raw vLLM
/// engine's `OpenAI` model listing after its health endpoint reports ready.
async fn fetch_service_metadata(
    http_client: &reqwest::Client,
    base_url: &str,
) -> Result<ResolvedServiceMetadata, EmbedError> {
    let health_url = format!("{base_url}/health");
    let response = http_client
        .get(&health_url)
        .send()
        .await
        .map_err(|send_error| EmbedError::Config {
            message: format!(
                "could not reach the SigLIP service health check at {health_url} \
                 (is the service running and PARETO_SIGLIP_URL correct?): {send_error}"
            ),
        })?;
    let status_code = response.status().as_u16();
    let response_body = response
        .bytes()
        .await
        .map_err(|body_error| EmbedError::Config {
            message: format!("failed to read the SigLIP /health response body: {body_error}"),
        })?;
    if !(200..300).contains(&status_code) {
        return Err(EmbedError::Config {
            message: format!(
                "SigLIP /health returned HTTP {status_code}: {}",
                summarize_error_response_body(&String::from_utf8_lossy(&response_body))
            ),
        });
    }
    if let Ok(health) = serde_json::from_slice::<HealthResponse>(&response_body) {
        return validate_detailed_health_metadata(health);
    }

    let models_url = format!("{base_url}/v1/models");
    let response = http_client
        .get(&models_url)
        .send()
        .await
        .map_err(|send_error| EmbedError::Config {
            message: format!("could not reach vLLM model discovery at {models_url}: {send_error}"),
        })?;
    let status_code = response.status().as_u16();
    let response_body = response
        .bytes()
        .await
        .map_err(|body_error| EmbedError::Config {
            message: format!("failed to read vLLM /v1/models response: {body_error}"),
        })?;
    if !(200..300).contains(&status_code) {
        return Err(EmbedError::Config {
            message: format!(
                "vLLM /v1/models returned HTTP {status_code}: {}",
                summarize_error_response_body(&String::from_utf8_lossy(&response_body))
            ),
        });
    }
    let models_response: OpenAiModelsResponse =
        serde_json::from_slice(&response_body).map_err(|parse_error| EmbedError::Config {
            message: format!("vLLM /v1/models returned invalid JSON: {parse_error}"),
        })?;
    let expected_served_model_name = format!("{DEFAULT_SIGLIP_MODEL}@{DEFAULT_SIGLIP_REVISION}");
    if !models_response
        .data
        .iter()
        .any(|model| model.id == expected_served_model_name)
    {
        return Err(EmbedError::Config {
            message: format!("vLLM does not serve the pinned model {expected_served_model_name:?}"),
        });
    }
    Ok(ResolvedServiceMetadata {
        request_model_id: expected_served_model_name,
        index_model_id: DEFAULT_SIGLIP_MODEL.to_owned(),
        revision: DEFAULT_SIGLIP_REVISION.to_owned(),
        dimension: DEFAULT_SIGLIP_DIMENSION,
        text_input_preparation: TextInputPreparation::VllmTokenIds {
            tokenize_endpoint_url: format!("{base_url}/tokenize"),
        },
    })
}

fn validate_detailed_health_metadata(
    health: HealthResponse,
) -> Result<ResolvedServiceMetadata, EmbedError> {
    if health.dim == 0 {
        return Err(EmbedError::Config {
            message: "SigLIP /health reported an embedding dimension of 0".to_string(),
        });
    }
    // The contract reports `status: "ok"` when healthy; a non-empty status that
    // is anything else means the service is up but not ready to serve.
    if !health.status.trim().is_empty() && !health.status.eq_ignore_ascii_case("ok") {
        return Err(EmbedError::Config {
            message: format!(
                "SigLIP /health reported status {:?} (expected \"ok\")",
                health.status
            ),
        });
    }
    Ok(ResolvedServiceMetadata {
        request_model_id: health.model_id.clone(),
        index_model_id: health.model_id,
        revision: health.revision,
        dimension: health.dim,
        text_input_preparation: TextInputPreparation::RawText,
    })
}
