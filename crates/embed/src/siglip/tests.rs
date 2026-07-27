//! Tests for [`SigLip2Embedder`] against wiremock servers that implement the
//! SigLIP service contracts (`/health`, `/v1/embeddings`, and `/v2/embed`).
//! No real model or GPU is involved: the fake responders derive each returned
//! vector from the input so ordering can be asserted.

use std::time::Duration;

use base64::Engine as _;
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

use super::{
    DEFAULT_SIGLIP_DIMENSION, DEFAULT_SIGLIP_MODEL, DEFAULT_SIGLIP_REVISION,
    DEFAULT_SIGLIP_TEXT_MAX_TOKEN_LENGTH, SigLip2Config, SigLip2Embedder,
    fixed_length_vllm_token_ids,
};
use crate::EmbeddingProvider;
use crate::error::EmbedError;

/// What a fake SigLIP server reports and returns. `returned_dimension` can
/// differ from the advertised `dimension` to exercise the mismatch guard;
/// `fail_first_image_requests` makes the first N `/v2/embed` calls fail
/// with `failure_status_code` to exercise the retry classification.
#[derive(Clone)]
struct FakeSiglipConfig {
    model_id: String,
    dimension: usize,
    returned_dimension: usize,
    fail_first_image_requests: u64,
    failure_status_code: u16,
    use_vllm_model_discovery: bool,
}

impl FakeSiglipConfig {
    fn healthy(model_id: &str, dimension: usize) -> Self {
        Self {
            model_id: model_id.to_string(),
            dimension,
            returned_dimension: dimension,
            fail_first_image_requests: 0,
            failure_status_code: 503,
            use_vllm_model_discovery: false,
        }
    }
}

struct FakeSiglipServer {
    base_url: String,
    mock_server: MockServer,
}

impl FakeSiglipServer {
    async fn recorded_requests(&self) -> Vec<Request> {
        self.mock_server
            .received_requests()
            .await
            .expect("wiremock request recording is enabled")
    }

    async fn recorded_request_paths(&self) -> Vec<String> {
        self.recorded_requests()
            .await
            .iter()
            .map(|request| request.url.path().to_owned())
            .collect()
    }

    async fn image_request_count(&self) -> usize {
        self.recorded_requests()
            .await
            .iter()
            .filter(|request| request.url.path() == "/v2/embed")
            .count()
    }
}

async fn spawn_fake_siglip_server(config: FakeSiglipConfig) -> FakeSiglipServer {
    let mock_server = MockServer::start().await;
    let health_field = |value: serde_json::Value| {
        if config.use_vllm_model_discovery {
            serde_json::Value::Null
        } else {
            value
        }
    };
    Mock::given(method("GET"))
        .and(path("/health"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "status": health_field(serde_json::json!("ok")),
            "model_id": health_field(serde_json::json!(config.model_id)),
            "revision": health_field(serde_json::json!(DEFAULT_SIGLIP_REVISION)),
            "dim": health_field(serde_json::json!(config.dimension)),
        })))
        .mount(&mock_server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "object": "list",
            "data": [{
                "id": format!("{DEFAULT_SIGLIP_MODEL}@{DEFAULT_SIGLIP_REVISION}"),
                "object": "model"
            }]
        })))
        .mount(&mock_server)
        .await;
    Mock::given(method("POST"))
        .and(path("/tokenize"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "count": 3,
            "max_model_len": DEFAULT_SIGLIP_TEXT_MAX_TOKEN_LENGTH,
            "tokens": [235_250, 42, 1]
        })))
        .mount(&mock_server)
        .await;
    if config.fail_first_image_requests > 0 {
        // Mounted ahead of the success mock (lower number = higher priority)
        // and limited to the first N calls, after which image requests fall
        // through to the success responder below.
        Mock::given(method("POST"))
            .and(path("/v2/embed"))
            .respond_with(
                ResponseTemplate::new(config.failure_status_code)
                    .set_body_raw(r#"{"error":"Rate exceeded."}"#, "application/json"),
            )
            .up_to_n_times(config.fail_first_image_requests)
            .with_priority(1)
            .mount(&mock_server)
            .await;
    }
    // The client's request contract rides the matchers: a request with the
    // wrong model/embedding_types (Cohere) or dimensions/encoding_format
    // (OpenAI) matches no mock and surfaces as an unmatched-request failure.
    Mock::given(method("POST"))
        .and(path("/v2/embed"))
        .and(body_partial_json(serde_json::json!({
            "model": config.model_id,
            "embedding_types": ["float"],
        })))
        .respond_with(FakeCohereImageEmbeddings {
            returned_dimension: config.returned_dimension,
        })
        .mount(&mock_server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .and(body_partial_json(serde_json::json!({
            "dimensions": config.dimension,
            "encoding_format": "base64",
        })))
        .respond_with(FakeOpenAiTextEmbeddings {
            returned_dimension: config.returned_dimension,
        })
        .mount(&mock_server)
        .await;
    FakeSiglipServer {
        base_url: mock_server.uri(),
        mock_server,
    }
}

/// Fake `/v1/embeddings` (`OpenAI` text) responder. The returned vector's
/// leading component echoes the input's length (plain string) or its
/// non-padding token count (token-id array) so the client's routing and
/// padding are verifiable.
struct FakeOpenAiTextEmbeddings {
    returned_dimension: usize,
}

impl Respond for FakeOpenAiTextEmbeddings {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let parsed: serde_json::Value =
            serde_json::from_slice(&request.body).expect("OpenAI request body is JSON");
        let requested_model_id = parsed["model"].as_str().expect("OpenAI model is a string");
        let input_length = match &parsed["input"] {
            serde_json::Value::String(input_text) => {
                u16::try_from(input_text.len()).expect("test input fits in u16")
            }
            serde_json::Value::Array(token_ids) => {
                assert_eq!(token_ids.len(), DEFAULT_SIGLIP_TEXT_MAX_TOKEN_LENGTH);
                u16::try_from(
                    token_ids
                        .iter()
                        .filter(|token_id| token_id.as_u64() != Some(0))
                        .count(),
                )
                .expect("test token count fits in u16")
            }
            unexpected_input => panic!("unexpected OpenAI input: {unexpected_input:?}"),
        };
        let embedding =
            vector_with_leading_marker(f32::from(input_length), self.returned_dimension);
        ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "object": "list",
            "data": [{
                "object": "embedding",
                "embedding": encode_openai_base64_embedding(&embedding),
                "index": 0
            }],
            "model": requested_model_id,
            "usage": { "prompt_tokens": 1, "total_tokens": 1 }
        }))
    }
}

/// Fake `/v2/embed` (Cohere images) responder. Each image vector's first
/// component echoes the first byte of the decoded JPEG so the client's
/// ordering (within and across chunks) is verifiable.
struct FakeCohereImageEmbeddings {
    returned_dimension: usize,
}

impl Respond for FakeCohereImageEmbeddings {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let parsed: serde_json::Value =
            serde_json::from_slice(&request.body).expect("Cohere request body is JSON");
        let images = parsed["images"].as_array().expect("images is an array");
        let embeddings: Vec<Vec<f32>> = images
            .iter()
            .map(|image_data_uri| {
                let encoded_image = image_data_uri
                    .as_str()
                    .expect("image is a data URI")
                    .strip_prefix("data:image/jpeg;base64,")
                    .expect("JPEG data URI prefix");
                let jpeg_bytes = base64::engine::general_purpose::STANDARD
                    .decode(encoded_image)
                    .expect("valid base64");
                unit_vector_with_marker(
                    jpeg_bytes.first().copied().unwrap_or(0),
                    self.returned_dimension,
                )
            })
            .collect();
        ResponseTemplate::new(200)
            .set_body_json(serde_json::json!({ "embeddings": { "float": embeddings } }))
    }
}

fn encode_openai_base64_embedding(embedding: &[f32]) -> String {
    let embedding_bytes: Vec<u8> = embedding
        .iter()
        .flat_map(|component| component.to_le_bytes())
        .collect();
    base64::engine::general_purpose::STANDARD.encode(embedding_bytes)
}

fn vector_with_leading_marker(marker: f32, dimension: usize) -> Vec<f32> {
    let mut vector = vec![0.0_f32; dimension];
    if let Some(first) = vector.first_mut() {
        *first = marker;
    }
    vector
}

fn unit_vector_with_marker(marker: u8, dimension: usize) -> Vec<f32> {
    let mut embedding = vec![0.0; dimension];
    let marker_component = f32::from(marker) / 255.0;
    if let Some(first_component) = embedding.first_mut() {
        *first_component = marker_component;
    }
    if dimension > 1 {
        embedding[1] = (1.0 - marker_component.powi(2)).sqrt();
    }
    embedding
}

fn config_for(base_url: &str, max_batch_size: usize) -> SigLip2Config {
    SigLip2Config {
        base_url: base_url.to_string(),
        request_timeout: Duration::from_secs(5),
        max_batch_size,
    }
}

#[test]
fn vllm_token_ids_preserve_eos_and_use_fixed_right_padding() {
    let short_token_ids = fixed_length_vllm_token_ids(vec![235_250, 42, 1]);
    assert_eq!(short_token_ids.len(), DEFAULT_SIGLIP_TEXT_MAX_TOKEN_LENGTH);
    assert_eq!(&short_token_ids[..3], &[235_250, 42, 1]);
    assert!(short_token_ids[3..].iter().all(|token_id| *token_id == 0));

    let long_token_ids: Vec<u32> = (0..100).collect();
    let fixed_token_ids = fixed_length_vllm_token_ids(long_token_ids);
    assert_eq!(fixed_token_ids.len(), DEFAULT_SIGLIP_TEXT_MAX_TOKEN_LENGTH);
    assert_eq!(&fixed_token_ids[..63], &(0..63).collect::<Vec<_>>());
    assert_eq!(
        fixed_token_ids[63], 99,
        "the terminal EOS token is retained"
    );
}

#[tokio::test]
async fn raw_vllm_discovery_uses_padded_token_ids_for_text() {
    let mut fake_vllm_config =
        FakeSiglipConfig::healthy(DEFAULT_SIGLIP_MODEL, DEFAULT_SIGLIP_DIMENSION);
    fake_vllm_config.use_vllm_model_discovery = true;
    let server = spawn_fake_siglip_server(fake_vllm_config).await;
    let embedder = SigLip2Embedder::new(config_for(&server.base_url, 32))
        .await
        .expect("raw vLLM model discovery");

    let embedding = embedder
        .embed_text("direct vLLM text")
        .await
        .expect("token-id embedding");

    assert_eq!(embedding.len(), DEFAULT_SIGLIP_DIMENSION);
    assert_eq!(embedding[0].to_bits(), 3.0_f32.to_bits());
    assert_eq!(
        embedder.model_id(),
        format!("siglip/{DEFAULT_SIGLIP_MODEL}")
    );
    let requests = server.recorded_requests().await;
    let request_paths: Vec<&str> = requests.iter().map(|request| request.url.path()).collect();
    assert_eq!(
        request_paths,
        ["/health", "/v1/models", "/tokenize", "/v1/embeddings"]
    );
    let embedding_request_body: serde_json::Value =
        serde_json::from_slice(&requests[3].body).expect("embedding request JSON");
    let token_ids = embedding_request_body["input"]
        .as_array()
        .expect("token IDs are an array");
    assert_eq!(token_ids.len(), DEFAULT_SIGLIP_TEXT_MAX_TOKEN_LENGTH);
    assert_eq!(token_ids[0], 235_250);
    assert_eq!(token_ids[1], 42);
    assert_eq!(token_ids[2], 1);
    assert!(token_ids[3..].iter().all(|token_id| token_id == 0));
}

#[tokio::test]
async fn image_embedding_uses_cohere_endpoint_and_preserves_order() {
    let server = spawn_fake_siglip_server(FakeSiglipConfig::healthy("gpu-model", 4)).await;
    let embedder = SigLip2Embedder::new(config_for(&server.base_url, 32))
        .await
        .expect("Cohere-compatible health handshake");

    let embeddings = embedder
        .embed_images_jpeg(&[vec![2, 0], vec![3, 0]])
        .await
        .expect("Cohere-compatible image embeddings");

    assert_eq!(embeddings[0][0].to_bits(), (2.0_f32 / 255.0).to_bits());
    assert_eq!(embeddings[1][0].to_bits(), (3.0_f32 / 255.0).to_bits());
    let request_paths = server.recorded_request_paths().await;
    assert_eq!(request_paths[1], "/v2/embed");
    assert_eq!(
        request_paths.len(),
        2,
        "one health request and one image request"
    );
}

#[tokio::test]
async fn health_resolves_the_model_id_and_dimension() {
    let server = spawn_fake_siglip_server(FakeSiglipConfig::healthy(
        "google/siglip2-so400m-patch16-384",
        1152,
    ))
    .await;
    let embedder = SigLip2Embedder::new(config_for(&server.base_url, 32))
        .await
        .expect("health resolves the model");
    assert_eq!(embedder.dimension(), 1152);
    assert_eq!(
        embedder.model_id(),
        "siglip/google/siglip2-so400m-patch16-384"
    );
    assert_eq!(embedder.max_batch_size(), 32);
}

#[tokio::test]
async fn embed_image_posts_a_batch_of_one_and_returns_the_vector() {
    let server = spawn_fake_siglip_server(FakeSiglipConfig::healthy("m", 4)).await;
    let embedder = SigLip2Embedder::new(config_for(&server.base_url, 32))
        .await
        .expect("healthy");
    let vector = embedder
        .embed_image_jpeg(&[7, 0, 0])
        .await
        .expect("embed one image");
    assert_eq!(vector.len(), 4);
    // The fake echoes the first JPEG byte into the leading component; small
    // integers round-trip through JSON exactly, so compare bit patterns.
    assert_eq!(
        vector[0].to_bits(),
        (7.0_f32 / 255.0).to_bits(),
        "the returned vector must be the input's"
    );
    assert_eq!(server.image_request_count().await, 1);
}

#[tokio::test]
async fn embed_images_batches_preserve_order_across_chunks() {
    let server = spawn_fake_siglip_server(FakeSiglipConfig::healthy("m", 4)).await;
    // max_batch_size 2 over 5 images forces chunking into 2 + 2 + 1 requests.
    let embedder = SigLip2Embedder::new(config_for(&server.base_url, 2))
        .await
        .expect("healthy");
    let images: Vec<Vec<u8>> = (0..5_u8).map(|marker| vec![marker, 0, 0]).collect();
    let embeddings = embedder
        .embed_images_jpeg(&images)
        .await
        .expect("embed batch");
    assert_eq!(embeddings.len(), 5);
    let leading_markers: Vec<f32> = embeddings.iter().map(|embedding| embedding[0]).collect();
    assert_eq!(
        leading_markers,
        vec![0.0, 1.0, 2.0, 3.0, 4.0]
            .into_iter()
            .map(|marker| marker / 255.0)
            .collect::<Vec<_>>(),
        "order must be preserved within and across chunks"
    );
    assert_eq!(
        server.image_request_count().await,
        3,
        "5 images at max_batch_size 2 must be 3 POSTs"
    );
}

#[tokio::test]
async fn empty_image_batch_makes_no_request() {
    let server = spawn_fake_siglip_server(FakeSiglipConfig::healthy("m", 4)).await;
    let embedder = SigLip2Embedder::new(config_for(&server.base_url, 32))
        .await
        .expect("healthy");
    let embeddings = embedder.embed_images_jpeg(&[]).await.expect("empty batch");
    assert!(embeddings.is_empty());
    assert_eq!(server.image_request_count().await, 0);
}

#[tokio::test]
async fn embed_text_returns_a_vector_of_the_model_dimension() {
    let server = spawn_fake_siglip_server(FakeSiglipConfig::healthy("m", 6)).await;
    let embedder = SigLip2Embedder::new(config_for(&server.base_url, 32))
        .await
        .expect("healthy");
    let vector = embedder
        .embed_text("a red cube on a table")
        .await
        .expect("embed text");
    assert_eq!(vector.len(), 6);
}

#[tokio::test]
async fn text_embedding_uses_openai_base64_endpoint_and_returns_the_vector() {
    let server = spawn_fake_siglip_server(FakeSiglipConfig::healthy("cpu-model", 6)).await;
    let embedder = SigLip2Embedder::new(config_for(&server.base_url, 32))
        .await
        .expect("OpenAI-compatible health handshake");

    let query_text = "a red cube";
    let vector = embedder
        .embed_text(query_text)
        .await
        .expect("OpenAI-compatible text embedding");

    assert_eq!(vector.len(), 6);
    let expected_input_length = u16::try_from(query_text.len()).expect("test input fits in u16");
    assert_eq!(
        vector[0].to_bits(),
        f32::from(expected_input_length).to_bits()
    );
    let request_paths = server.recorded_request_paths().await;
    assert_eq!(
        request_paths.len(),
        2,
        "one health request and one text request"
    );
    assert_eq!(request_paths[1], "/v1/embeddings");
}

#[tokio::test]
async fn returned_vector_of_the_wrong_length_is_a_dimension_mismatch() {
    let server = spawn_fake_siglip_server(FakeSiglipConfig {
        returned_dimension: 3,
        ..FakeSiglipConfig::healthy("m", 4)
    })
    .await;
    let embedder = SigLip2Embedder::new(config_for(&server.base_url, 32))
        .await
        .expect("health still advertises dim 4");
    let error = embedder
        .embed_image_jpeg(&[1, 2, 3])
        .await
        .expect_err("a short vector must fail");
    assert!(
        matches!(error, EmbedError::InvalidResponse { ref message } if message.contains("dimension 3")),
        "unexpected error: {error:?}"
    );
}

#[tokio::test]
async fn transient_503s_are_retried_until_success() {
    let mut config = FakeSiglipConfig::healthy("retry-model", 4);
    config.fail_first_image_requests = 2;
    config.failure_status_code = 503;
    let server = spawn_fake_siglip_server(config).await;
    let embedder = SigLip2Embedder::new(config_for(&server.base_url, 8))
        .await
        .expect("construct embedder");

    let vector = embedder
        .embed_image_jpeg(&[7_u8, 1, 2])
        .await
        .expect("embed succeeds after transient failures");
    assert!((vector[0] - (7.0 / 255.0)).abs() < f32::EPSILON);
    assert_eq!(
        server.image_request_count().await,
        3,
        "two 503 attempts then the success"
    );
}

#[tokio::test]
async fn a_client_error_is_fatal_and_never_retried() {
    let mut config = FakeSiglipConfig::healthy("fatal-model", 4);
    config.fail_first_image_requests = 1;
    config.failure_status_code = 400;
    let server = spawn_fake_siglip_server(config).await;
    let embedder = SigLip2Embedder::new(config_for(&server.base_url, 8))
        .await
        .expect("construct embedder");

    let embed_error = embedder
        .embed_image_jpeg(&[9_u8])
        .await
        .expect_err("a 400 is fatal");
    assert!(
        matches!(embed_error, EmbedError::Api { status: 400, .. }),
        "unexpected error: {embed_error:?}"
    );
    assert_eq!(
        server.image_request_count().await,
        1,
        "client errors must not burn retries"
    );
}

#[tokio::test]
async fn empty_base_url_is_a_config_error() {
    let error = SigLip2Embedder::new(config_for("   ", 32))
        .await
        .expect_err("empty URL must fail");
    assert!(
        matches!(error, EmbedError::Config { ref message } if message.contains("PARETO_SIGLIP_URL")),
        "unexpected error: {error:?}"
    );
}

#[tokio::test]
async fn zero_max_batch_size_is_a_config_error() {
    let error = SigLip2Embedder::new(config_for("http://127.0.0.1:9", 0))
        .await
        .expect_err("zero batch must fail");
    assert!(matches!(error, EmbedError::Config { .. }));
}
