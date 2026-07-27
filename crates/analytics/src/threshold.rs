use nutype::nutype;

use crate::error::AnalyticsError;

/// A cosine-similarity threshold in `(0.0, 1.0]`, parsed once at the boundary
/// via [`SimilarityThreshold::parse`] so downstream comparisons can trust the
/// range. Used by [`crate::find_duplicate_episodes`] (a sensible duplicate
/// default is `0.97`).
#[nutype(
    const_fn,
    validate(finite, greater = 0.0, less_or_equal = 1.0),
    derive(Debug, Clone, Copy, PartialEq, Serialize)
)]
pub struct SimilarityThreshold(f32);

impl SimilarityThreshold {
    /// Parses a raw threshold, accepting only finite values in `(0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`AnalyticsError::InvalidArgument`] for NaN, infinities, zero,
    /// negatives, and values above `1.0`.
    pub fn parse(raw_threshold: f32) -> Result<Self, AnalyticsError> {
        Self::try_new(raw_threshold).map_err(|_| AnalyticsError::InvalidArgument {
            detail: format!(
                "similarity threshold must be a finite value in (0.0, 1.0], got {raw_threshold}"
            ),
        })
    }

    #[must_use]
    pub const fn value(self) -> f32 {
        self.into_inner()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_accepts_the_half_open_unit_interval() {
        for valid_threshold in [f32::MIN_POSITIVE, 0.5, 0.97, 1.0] {
            let threshold = SimilarityThreshold::parse(valid_threshold)
                .unwrap_or_else(|error| panic!("{valid_threshold} must parse: {error}"));
            assert!((threshold.value() - valid_threshold).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn parse_rejects_out_of_range_and_non_finite_values() {
        for invalid_threshold in [0.0, -0.5, 1.000_1, 2.0, f32::NAN, f32::INFINITY] {
            let rejection = SimilarityThreshold::parse(invalid_threshold)
                .expect_err("out-of-range threshold must be rejected");
            assert!(
                matches!(rejection, AnalyticsError::InvalidArgument { .. }),
                "unexpected error for {invalid_threshold}: {rejection}"
            );
        }
    }
}
