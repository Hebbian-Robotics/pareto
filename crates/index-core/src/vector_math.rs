//! Shared embedding-vector math contracts.

/// Scales a vector to unit L2 norm in place.
///
/// The sum is accumulated in `f64` for stable normalization of high-dimensional
/// embeddings. Only a genuine zero vector is left unchanged; `f64::EPSILON` is
/// a spacing around `1.0`, not a meaningful lower bound for vector magnitude.
pub fn l2_normalize(vector: &mut [f32]) {
    let sum_of_squares: f64 = vector
        .iter()
        .map(|component| f64::from(*component).powi(2))
        .sum();
    let l2_norm = sum_of_squares.sqrt();
    if l2_norm > 0.0 {
        for component in vector.iter_mut() {
            #[allow(clippy::cast_possible_truncation)]
            {
                *component = (f64::from(*component) / l2_norm) as f32;
            }
        }
    }
}

/// Cosine similarity of two unit vectors, clamped to the cosine range.
///
/// Callers own the invariant that both vectors are unit length and have the
/// same dimension. The dot product accumulates in `f64` to limit rounding
/// error for high-dimensional embeddings.
#[must_use]
pub fn unit_cosine(left: &[f32], right: &[f32]) -> f32 {
    let dot_product: f64 = left
        .iter()
        .zip(right)
        .map(|(left_component, right_component)| {
            f64::from(*left_component) * f64::from(*right_component)
        })
        .sum();
    #[allow(clippy::cast_possible_truncation)]
    {
        dot_product.clamp(-1.0, 1.0) as f32
    }
}

/// Converts `LanceDB`'s squared-L2 distance between unit vectors to cosine.
#[must_use]
pub fn cosine_from_squared_l2_distance(squared_l2_distance: f32) -> f32 {
    (1.0 - squared_l2_distance / 2.0).clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_scales_nonzero_vectors_and_preserves_zero_vectors() {
        let mut vector = [3.0_f32, 4.0];
        l2_normalize(&mut vector);
        assert!((vector[0] - 0.6).abs() < 1e-6);
        assert!((vector[1] - 0.8).abs() < 1e-6);

        let mut zero_vector = [0.0_f32; 4];
        l2_normalize(&mut zero_vector);
        assert!(zero_vector.iter().all(|component| component.to_bits() == 0));
    }

    #[test]
    fn normalization_does_not_discard_nonzero_subnormal_magnitudes() {
        let mut vector = [f32::MIN_POSITIVE / 2.0, 0.0];
        l2_normalize(&mut vector);
        assert_eq!(
            vector.map(f32::to_bits),
            [1.0_f32.to_bits(), 0.0_f32.to_bits()]
        );
    }

    #[test]
    fn cosine_contract_maps_known_geometry_and_clamps_rounding_error() {
        assert!((unit_cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!(unit_cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
        assert_eq!(
            unit_cosine(&[1.000_1, 0.0], &[1.000_1, 0.0]).to_bits(),
            1.0_f32.to_bits()
        );

        assert_eq!(
            cosine_from_squared_l2_distance(0.0).to_bits(),
            1.0_f32.to_bits()
        );
        assert_eq!(
            cosine_from_squared_l2_distance(2.0).to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            cosine_from_squared_l2_distance(4.0).to_bits(),
            (-1.0_f32).to_bits()
        );
        assert_eq!(
            cosine_from_squared_l2_distance(4.5).to_bits(),
            (-1.0_f32).to_bits()
        );
        assert_eq!(
            cosine_from_squared_l2_distance(-0.001).to_bits(),
            1.0_f32.to_bits()
        );
    }
}
