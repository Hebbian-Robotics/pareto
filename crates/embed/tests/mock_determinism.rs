//! Behavior tests for the deterministic mock embedding provider.

use pareto_embed::{EmbeddingProvider, MockEmbedder};

#[test]
fn mock_metadata_matches_the_contract() {
    let embedder = MockEmbedder::new();
    assert_eq!(embedder.model_id(), "mock/deterministic-v1");
    assert_eq!(embedder.dimension(), 1408);
    assert_eq!(embedder.max_batch_size(), 1);
}

/// Pins the first components of a known input to hardcoded bit patterns.
/// This is the cross-process/cross-release determinism guarantee: if this
/// test fails, existing indexes built with the mock are invalidated.
#[tokio::test]
async fn golden_snapshot_pins_text_and_image_determinism() {
    let embedder = MockEmbedder::new();
    let text_vector = embedder.embed_text("cat").await.expect("mock text embed");
    let image_vector = embedder
        .embed_image_jpeg(b"cat")
        .await
        .expect("mock image embed");
    let first_four_bit_patterns = |vector: &[f32]| {
        vector
            .iter()
            .take(4)
            .map(|component| component.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        first_four_bit_patterns(&text_vector),
        vec![0xBCEC_61C5, 0x3B3D_CF70, 0x3AC4_426C, 0x3D30_D546],
    );
    assert_eq!(
        first_four_bit_patterns(&image_vector),
        vec![0x3C4D_83D3, 0xBCE0_0D5A, 0x3D08_335F, 0x3CE8_E634],
    );
}
