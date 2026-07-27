//! Serde types for the self-hosted SigLIP 2 embedding service HTTP contract.
//!
//! The supported services expose a shared health endpoint plus standard
//! provider contracts (see the crate docs on [`super::SigLip2Embedder`]):
//! - `GET /health` -> [`HealthResponse`]
//! - `POST /v1/embeddings` (body [`OpenAiEmbeddingRequest`]) -> an OpenAI-style
//!   response with base64-encoded little-endian `f32` values
//! - `POST /v2/embed` (body [`CohereEmbeddingRequest`]) -> a Cohere-style
//!   response with float image embeddings

use base64::Engine as _;
use serde::{Deserialize, Serialize};

/// `GET /health` response: the resolved model id, embedding dimension, and the
/// device the service is running on. The embedder reads `model_id` and `dim`
/// at construction so nothing about the model is hardcoded.
#[derive(Debug, Deserialize)]
pub(crate) struct HealthResponse {
    #[serde(default)]
    pub(crate) status: String,
    pub(crate) model_id: String,
    pub(crate) revision: String,
    pub(crate) dim: usize,
}

#[derive(Debug, Deserialize)]
pub(crate) struct OpenAiModelsResponse {
    pub(crate) data: Vec<OpenAiModel>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct OpenAiModel {
    pub(crate) id: String,
}

#[derive(Debug, Serialize)]
pub(crate) struct VllmTokenizeRequest<'request> {
    pub(crate) model: &'request str,
    pub(crate) prompt: &'request str,
}

#[derive(Debug, Deserialize)]
pub(crate) struct VllmTokenizeResponse {
    pub(crate) tokens: Vec<u32>,
}

/// OpenAI-compatible text request. Supplying the model and native dimension
/// makes a routing or artifact mismatch fail at the server boundary rather
/// than silently returning vectors from a different embedding space.
#[derive(Debug, Serialize)]
pub(crate) struct OpenAiEmbeddingRequest<'request> {
    pub(crate) input: OpenAiEmbeddingInput<'request>,
    pub(crate) model: &'request str,
    pub(crate) encoding_format: OpenAiEmbeddingEncodingFormat,
    pub(crate) dimensions: usize,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum OpenAiEmbeddingInput<'request> {
    Text(&'request str),
    TokenIds(Vec<u32>),
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum OpenAiEmbeddingEncodingFormat {
    Base64,
}

#[derive(Debug, Serialize)]
pub(crate) struct CohereEmbeddingRequest<'request> {
    pub(crate) model: &'request str,
    pub(crate) images: Vec<String>,
    pub(crate) embedding_types: [CohereEmbeddingType; 1],
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum CohereEmbeddingType {
    Float,
}

#[derive(Debug, Deserialize)]
struct CohereEmbeddingResponse {
    embeddings: CohereFloatEmbeddings,
}

#[derive(Debug, Deserialize)]
struct CohereFloatEmbeddings {
    float: Vec<Vec<f32>>,
}

pub(crate) fn decode_cohere_float_embeddings(
    response_body: &[u8],
    expected_count: usize,
    expected_dimension: usize,
) -> Result<Vec<Vec<f32>>, String> {
    let parsed_response: CohereEmbeddingResponse =
        serde_json::from_slice(response_body).map_err(|parse_error| {
            format!("failed to parse Cohere embedding response JSON: {parse_error}")
        })?;
    let embeddings = parsed_response.embeddings.float;
    if embeddings.len() != expected_count {
        return Err(format!(
            "SigLIP returned {} embeddings for {expected_count} inputs",
            embeddings.len()
        ));
    }
    for embedding in &embeddings {
        if embedding.len() != expected_dimension {
            return Err(format!(
                "SigLIP returned embedding dimension {}, expected {expected_dimension}",
                embedding.len()
            ));
        }
        if embedding.iter().any(|component| !component.is_finite()) {
            return Err("Cohere embedding contains a non-finite component".to_owned());
        }
        let squared_norm: f32 = embedding
            .iter()
            .map(|component| component * component)
            .sum();
        let embedding_norm = squared_norm.sqrt();
        if (embedding_norm - 1.0).abs() > 1e-2 {
            return Err(format!(
                "Cohere embedding L2 norm {embedding_norm} is outside the accepted unit-normalized tolerance"
            ));
        }
    }
    Ok(embeddings)
}

#[derive(Debug, Deserialize)]
struct OpenAiEmbeddingResponse {
    data: Vec<OpenAiEmbeddingData>,
    model: String,
}

#[derive(Debug, Deserialize)]
struct OpenAiEmbeddingData {
    embedding: String,
    index: usize,
}

/// Decodes an OpenAI-compatible base64 response into input order and validates
/// its model identity, cardinality, indexes, dimension, and numeric values.
pub(crate) fn decode_openai_base64_embeddings(
    response_body: &[u8],
    expected_model_id: &str,
    expected_count: usize,
    expected_dimension: usize,
) -> Result<Vec<Vec<f32>>, String> {
    let parsed_response: OpenAiEmbeddingResponse =
        serde_json::from_slice(response_body).map_err(|parse_error| {
            format!("failed to parse OpenAI embedding response JSON: {parse_error}")
        })?;
    if parsed_response.model != expected_model_id {
        return Err(format!(
            "embedding response model {:?} does not match requested model {expected_model_id:?}",
            parsed_response.model
        ));
    }
    if parsed_response.data.len() != expected_count {
        return Err(format!(
            "SigLIP returned {} embeddings for {expected_count} inputs",
            parsed_response.data.len()
        ));
    }

    let mut embeddings_by_input_index: Vec<Option<Vec<f32>>> =
        (0..expected_count).map(|_| None).collect();
    for embedding_data in parsed_response.data {
        let Some(embedding_slot) = embeddings_by_input_index.get_mut(embedding_data.index) else {
            return Err(format!(
                "embedding response index {} is outside the expected range 0..{expected_count}",
                embedding_data.index
            ));
        };
        if embedding_slot.is_some() {
            return Err(format!(
                "embedding response contains duplicate index {}",
                embedding_data.index
            ));
        }
        *embedding_slot = Some(decode_openai_base64_embedding(
            &embedding_data.embedding,
            expected_dimension,
        )?);
    }

    embeddings_by_input_index
        .into_iter()
        .enumerate()
        .map(|(input_index, embedding)| {
            embedding
                .ok_or_else(|| format!("embedding response is missing input index {input_index}"))
        })
        .collect()
}

fn decode_openai_base64_embedding(
    encoded_embedding: &str,
    expected_dimension: usize,
) -> Result<Vec<f32>, String> {
    let embedding_bytes = base64::engine::general_purpose::STANDARD
        .decode(encoded_embedding)
        .map_err(|decode_error| {
            format!("embedding response contains invalid base64: {decode_error}")
        })?;
    let expected_byte_length = expected_dimension
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| "expected embedding byte length overflows the platform size".to_owned())?;
    if embedding_bytes.len() != expected_byte_length {
        return Err(format!(
            "base64 embedding contains {} bytes, expected {expected_byte_length} for dimension {expected_dimension}",
            embedding_bytes.len()
        ));
    }

    let mut embedding = Vec::with_capacity(expected_dimension);
    for component_bytes in embedding_bytes.chunks_exact(size_of::<f32>()) {
        let component = f32::from_le_bytes(
            component_bytes
                .try_into()
                .expect("chunks_exact guarantees one f32 per chunk"),
        );
        if !component.is_finite() {
            return Err("base64 embedding contains a non-finite component".to_owned());
        }
        embedding.push(component);
    }
    Ok(embedding)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openai_base64_response_preserves_f32_values_and_reorders_by_index() {
        let second_embedding = encode_f32_values(&[-0.0, -2.5]);
        let first_embedding = encode_f32_values(&[0.0, 1.25]);
        let response_body = serde_json::json!({
            "object": "list",
            "data": [
                { "object": "embedding", "embedding": second_embedding, "index": 1 },
                { "object": "embedding", "embedding": first_embedding, "index": 0 }
            ],
            "model": "google/siglip-model",
            "usage": { "prompt_tokens": 2, "total_tokens": 2 }
        })
        .to_string();

        let embeddings =
            decode_openai_base64_embeddings(response_body.as_bytes(), "google/siglip-model", 2, 2)
                .expect("valid OpenAI base64 response");

        let returned_bits: Vec<Vec<u32>> = embeddings
            .into_iter()
            .map(|embedding| embedding.into_iter().map(f32::to_bits).collect())
            .collect();
        assert_eq!(
            returned_bits,
            vec![
                vec![0.0_f32.to_bits(), 1.25_f32.to_bits()],
                vec![(-0.0_f32).to_bits(), (-2.5_f32).to_bits()]
            ]
        );
    }

    #[test]
    fn openai_base64_response_rejects_a_different_model() {
        let response_body = serde_json::json!({
            "data": [{ "embedding": encode_f32_values(&[1.0]), "index": 0 }],
            "model": "different/model"
        })
        .to_string();

        let error =
            decode_openai_base64_embeddings(response_body.as_bytes(), "expected/model", 1, 1)
                .expect_err("model identity must be enforced");

        assert!(error.contains("different/model"));
        assert!(error.contains("expected/model"));
    }

    #[test]
    fn cohere_float_response_rejects_non_unit_embeddings() {
        let response_body = serde_json::json!({
            "embeddings": { "float": [[2.0, 0.0]] }
        })
        .to_string();

        let error = decode_cohere_float_embeddings(response_body.as_bytes(), 1, 2)
            .expect_err("non-unit embedding must be rejected");

        assert!(error.contains("L2 norm"));
    }

    fn encode_f32_values(values: &[f32]) -> String {
        let encoded_bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        base64::engine::general_purpose::STANDARD.encode(encoded_bytes)
    }
}
