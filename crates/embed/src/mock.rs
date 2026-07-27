//! Deterministic embedding provider for tests and offline development.

use async_trait::async_trait;

use crate::EmbeddingProvider;
use crate::error::EmbedError;
use crate::hashing::{fnv1a_64, splitmix64_next, unit_interval_from_word};

const MOCK_MODEL_ID: &str = "mock/deterministic-v1";
const MOCK_EMBEDDING_DIMENSION: usize = 1408;
// Domain-separation tags keep the text and image "spaces" distinct so that
// embed_text(s) != embed_image_jpeg(s.as_bytes()).
const TEXT_DOMAIN_SEPARATION_TAG: &[u8] = b"pareto-mock-text:";
const IMAGE_DOMAIN_SEPARATION_TAG: &[u8] = b"pareto-mock-image:";

/// Embedding provider that derives L2-normalized 1408-dim vectors purely from
/// the input bytes (FNV-1a seed, splitmix64 expansion). The same input yields
/// a bit-identical vector in every process, on every platform.
#[derive(Debug, Clone, Copy, Default)]
pub struct MockEmbedder;

impl MockEmbedder {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

// The f64 -> f32 casts round deterministically under IEEE 754
// round-to-nearest-even, so truncation is not a determinism or correctness
// concern here.
#[allow(clippy::cast_possible_truncation)]
fn deterministic_unit_vector(domain_separation_tag: &[u8], input_bytes: &[u8]) -> Vec<f32> {
    let seed = fnv1a_64(&[domain_separation_tag, input_bytes]);
    let mut splitmix_state = seed;
    let mut components: Vec<f32> = (0..MOCK_EMBEDDING_DIMENSION)
        .map(|_component_index| {
            let pseudo_random_word = splitmix64_next(&mut splitmix_state);
            let centered_sample = unit_interval_from_word(pseudo_random_word).mul_add(2.0, -1.0);
            centered_sample as f32
        })
        .collect();
    let sum_of_squares: f64 = components
        .iter()
        .map(|component| f64::from(*component).powi(2))
        .sum();
    let l2_norm = sum_of_squares.sqrt();
    // A zero vector is unreachable for 1408 pseudo-random components, but
    // guard the division anyway.
    if l2_norm > f64::EPSILON {
        for component in &mut components {
            *component = (f64::from(*component) / l2_norm) as f32;
        }
    }
    components
}

#[async_trait]
impl EmbeddingProvider for MockEmbedder {
    fn model_id(&self) -> &str {
        MOCK_MODEL_ID
    }

    fn dimension(&self) -> usize {
        MOCK_EMBEDDING_DIMENSION
    }

    async fn embed_image_jpeg(&self, jpeg_bytes: &[u8]) -> Result<Vec<f32>, EmbedError> {
        Ok(deterministic_unit_vector(
            IMAGE_DOMAIN_SEPARATION_TAG,
            jpeg_bytes,
        ))
    }

    async fn embed_text(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        Ok(deterministic_unit_vector(
            TEXT_DOMAIN_SEPARATION_TAG,
            text.as_bytes(),
        ))
    }
}
