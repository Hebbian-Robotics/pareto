//! Exact frame-count, timestamp, and thumbnail validation shared by GPU clip
//! services. Keeping this arithmetic at one boundary prevents decode-only and
//! fused responses from silently assigning different frame ordinals.

use base64::Engine as _;
use serde::Serialize;

/// Practical request bound shared by both sidecar clients. Real clips contain
/// tens of samples; this prevents malformed inputs from allocating unbounded
/// response-validation state.
// COORDINATE: services/gpu-decode/app/decoder.py and app/schemas.py enforce
// the same wire-contract limit.
pub const MAX_REGULAR_FRAMES_PER_CLIP: u32 = 4_096;

const JPEG_MAGIC_BYTES: [u8; 3] = [0xff, 0xd8, 0xff];

/// Parsed expectations for one clip request.
#[derive(Debug)]
pub struct ClipSamplingContract {
    start_sec: f64,
    sampling_plan: ClipSamplingPlan,
}

/// Complete sampling schedule sent to the GPU service.
///
/// Rust owns the ffmpeg-compatible rounding and timestamp arithmetic. Python
/// maps the selection timestamps to decoder-specific source indices without
/// independently reconstructing the schedule.
#[derive(Debug, Clone, Serialize)]
pub struct ClipSamplingPlan {
    regular_source_timestamps: Vec<f64>,
    regular_selection_timestamps: Vec<f64>,
    last_episode_timestamp: f64,
}

impl ClipSamplingContract {
    /// Parses and validates the exact frame sampling expectations for one clip.
    ///
    /// # Errors
    ///
    /// Returns [`ClipSamplingContractError`] when the clip bounds, frame rates,
    /// maximum dimension, or resulting frame count violate the sampling contract.
    pub fn parse(
        start_sec: f64,
        end_sec: f64,
        sample_fps: f64,
        max_dim: u32,
        dataset_fps: f64,
    ) -> Result<Self, ClipSamplingContractError> {
        if !start_sec.is_finite() || !end_sec.is_finite() || start_sec < 0.0 || end_sec <= start_sec
        {
            return Err(ClipSamplingContractError::new(format!(
                "time span [{start_sec}, {end_sec}) must be finite, non-negative, and non-empty"
            )));
        }
        if !sample_fps.is_finite() || sample_fps <= 0.0 {
            return Err(ClipSamplingContractError::new(format!(
                "sample_fps must be positive and finite, got {sample_fps}"
            )));
        }
        if !dataset_fps.is_finite() || dataset_fps <= 0.0 {
            return Err(ClipSamplingContractError::new(format!(
                "dataset_fps must be positive and finite, got {dataset_fps}"
            )));
        }
        if max_dim < 2 {
            return Err(ClipSamplingContractError::new(format!(
                "max_dim must be at least 2, got {max_dim}"
            )));
        }

        // ffmpeg's `fps` filter uses AV_ROUND_NEAR_INF at EOF. Episode windows
        // are frame-aligned, so positive spans produce nearest-half-up counts.
        let regular_frame_count = ((end_sec - start_sec) * sample_fps).round();
        if !regular_frame_count.is_finite()
            || regular_frame_count > f64::from(MAX_REGULAR_FRAMES_PER_CLIP)
        {
            return Err(ClipSamplingContractError::new(format!(
                "clip requests approximately {regular_frame_count} regular frames; maximum is \
                 {MAX_REGULAR_FRAMES_PER_CLIP}"
            )));
        }
        // A window shorter than one sample interval (a degenerate episode, or
        // any episode shorter than 1/sample_fps at low sampling rates) yields
        // ZERO regular frames. That mirrors ffmpeg's fps filter on the CPU
        // path and is not an error: the endpoint frame decoded alongside the
        // regular set still represents the episode.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let regular_frame_count = regular_frame_count as u32;
        let regular_source_timestamps = (0..regular_frame_count)
            .map(|frame_ordinal| start_sec + f64::from(frame_ordinal) / sample_fps)
            .collect::<Vec<_>>();
        let regular_selection_timestamps = (0..regular_frame_count)
            .map(|frame_ordinal| start_sec + (f64::from(frame_ordinal) + 0.5) / sample_fps)
            .collect();
        let last_episode_timestamp = ((end_sec - start_sec) - 1.0 / dataset_fps).max(0.0);

        Ok(Self {
            start_sec,
            sampling_plan: ClipSamplingPlan {
                regular_source_timestamps,
                regular_selection_timestamps,
                last_episode_timestamp,
            },
        })
    }

    pub fn regular_source_timestamps(&self) -> &[f64] {
        &self.sampling_plan.regular_source_timestamps
    }

    pub fn last_episode_timestamp(&self) -> f64 {
        self.sampling_plan.last_episode_timestamp
    }

    pub fn sampling_plan(&self) -> &ClipSamplingPlan {
        &self.sampling_plan
    }

    pub fn rebase_regular_timestamp(&self, source_timestamp: f64) -> f64 {
        // Preserve the CPU path's exact operation order. Computing ordinal/fps
        // directly can differ in the low bits for a large source offset.
        source_timestamp - self.start_sec
    }

    /// Validates one response timestamp against its bit-exact expected value.
    ///
    /// # Errors
    ///
    /// Returns [`ClipSamplingContractError`] when the timestamps differ.
    pub fn validate_timestamp(
        actual_timestamp: f64,
        expected_timestamp: f64,
        frame_label: &str,
    ) -> Result<(), ClipSamplingContractError> {
        if actual_timestamp.to_bits() != expected_timestamp.to_bits() {
            return Err(ClipSamplingContractError::new(format!(
                "{frame_label} timestamp was {actual_timestamp}, expected {expected_timestamp}"
            )));
        }
        Ok(())
    }
}

/// Decodes a base64 thumbnail and validates its JPEG signature.
///
/// # Errors
///
/// Returns [`ClipSamplingContractError`] when the value is not valid base64 or
/// the decoded bytes do not begin with a JPEG signature.
pub fn decode_and_validate_thumbnail_jpeg(
    encoded_jpeg: &str,
    frame_label: &str,
) -> Result<Vec<u8>, ClipSamplingContractError> {
    let jpeg = base64::engine::general_purpose::STANDARD
        .decode(encoded_jpeg)
        .map_err(|decode_error| {
            ClipSamplingContractError::new(format!(
                "{frame_label} contains invalid base64 JPEG data: {decode_error}"
            ))
        })?;
    validate_thumbnail_jpeg_bytes(&jpeg, frame_label)?;
    Ok(jpeg)
}

/// Validates JPEG bytes received through a binary transport without changing
/// or re-encoding them.
///
/// # Errors
///
/// Returns [`ClipSamplingContractError`] when the bytes do not begin with a
/// JPEG signature.
pub fn validate_thumbnail_jpeg_bytes(
    jpeg: &[u8],
    frame_label: &str,
) -> Result<(), ClipSamplingContractError> {
    if !jpeg.starts_with(&JPEG_MAGIC_BYTES) {
        return Err(ClipSamplingContractError::new(format!(
            "{frame_label} does not have a JPEG signature"
        )));
    }
    Ok(())
}

/// Opaque contract-boundary failure. Callers classify it as invalid request or
/// invalid response depending on whether parsing happened before or after I/O.
#[derive(Debug, thiserror::Error)]
#[error("{detail}")]
pub struct ClipSamplingContractError {
    detail: String,
}

impl ClipSamplingContractError {
    fn new(detail: impl Into<String>) -> Self {
        Self {
            detail: detail.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_aligned_spans_match_ffmpeg_nearest_half_up_counting() {
        let dataset_fps = 30.0;
        let sample_fps = 6.5;
        let twelve_samples =
            ClipSamplingContract::parse(0.0, 56.0 / dataset_fps, sample_fps, 512, dataset_fps)
                .expect("frame-aligned window rounds downward");
        assert_eq!(twelve_samples.regular_source_timestamps().len(), 12);
        assert_eq!(
            twelve_samples.sampling_plan.regular_selection_timestamps[0].to_bits(),
            (0.5 / sample_fps).to_bits()
        );

        let thirteen_samples =
            ClipSamplingContract::parse(0.0, 58.0 / dataset_fps, sample_fps, 512, dataset_fps)
                .expect("frame-aligned window rounds upward");
        assert_eq!(thirteen_samples.regular_source_timestamps().len(), 13);
    }

    #[test]
    fn half_interval_tie_selects_the_frame_at_the_clip_endpoint() {
        let tied_sample = ClipSamplingContract::parse(0.0, 0.5, 1.0, 512, 30.0)
            .expect("ffmpeg rounds an exact half-interval tie upward");
        assert_eq!(tied_sample.regular_source_timestamps().len(), 1);
        assert_eq!(
            tied_sample.sampling_plan.regular_selection_timestamps[0].to_bits(),
            0.5_f64.to_bits()
        );
    }

    #[test]
    fn frame_count_bound_is_enforced_before_allocation() {
        let maximum = ClipSamplingContract::parse(0.0, 4_096.0, 1.0, 512, 30.0)
            .expect("maximum bounded request");
        assert_eq!(
            maximum.regular_source_timestamps().len(),
            usize::try_from(MAX_REGULAR_FRAMES_PER_CLIP).expect("limit fits usize")
        );
        assert!(ClipSamplingContract::parse(0.0, 4_097.0, 1.0, 512, 30.0).is_err());
    }
}
