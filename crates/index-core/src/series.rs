//! Downsampled per-episode state/action series persisted alongside the index,
//! so a DATASET-FREE serve pod can draw joint-trajectory plots synced to a
//! video playhead without opening the raw `LeRobot` dataset.
//!
//! One JSON object is written per episode at `series/ep{episode_index:05}.json`
//! (see [`crate::paths::series_storage_key`]). Each holds the episode's
//! `observation.state` and `action` vectors downsampled to a plot-friendly rate
//! (target `min(dataset_fps, 10)` Hz, capped at [`MAX_SERIES_SAMPLES`] samples)
//! together with the per-sample timestamps and the state/action dimensions, so
//! a single object read is self-describing.
//!
//! [`crate::build_index`] writes the series as part of every complete build. A
//! partial build simply has no `series/` object yet, so
//! [`crate::OpenedIndex::episode_series`] returns `None` and the serve path
//! reports the series unavailable (forward-compat).

use serde::{Deserialize, Serialize};
use pareto_lerobot::Dataset;
use pareto_storage::Storage;

use crate::error::IndexError;
use crate::paths;

/// The per-frame vector columns captured into the series.
const STATE_COLUMN: &str = "observation.state";
const ACTION_COLUMN: &str = "action";

/// Plot-friendly target rate ceiling: the series is downsampled to at most this
/// many samples per second (a slower dataset keeps its own rate).
const TARGET_SERIES_FPS: f64 = 10.0;

/// Hard cap on samples per episode, so a long episode's series object stays
/// small enough to fetch cheaply at serve time even after the fps downsample.
const MAX_SERIES_SAMPLES: usize = 600;

/// One episode's downsampled state/action series (the stored `series/ep*.json`
/// object, and the shape the serve path reads back).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpisodeSeries {
    pub episode_index: u32,
    /// The downsampled sample rate in Hz (`dataset_fps / stride`); `0.0` when
    /// the dataset fps is degenerate.
    pub fps_series: f32,
    /// Components per `observation.state` vector; `0` when the dataset has no
    /// state column.
    pub state_dims: usize,
    /// Components per `action` vector; `0` when the dataset has no action
    /// column.
    pub action_dims: usize,
    /// Episode-relative timestamp (seconds, 0 = episode start) of each sample.
    pub timestamps_sec: Vec<f32>,
    /// One state vector per timestamp; empty when the dataset has no state
    /// column.
    pub state: Vec<Vec<f32>>,
    /// One action vector per timestamp; empty when the dataset has no action
    /// column.
    pub action: Vec<Vec<f32>>,
}

/// Reads each episode's per-frame state/action rows from the raw dataset,
/// downsamples them, and writes one `series/ep*.json` object per episode.
/// Returns the number of series objects written. This is the SINGLE writer:
/// [`crate::build_index`] calls it while preparing a fresh immutable build.
///
/// The per-episode parquet decode is CPU-bound work between the (awaited)
/// storage writes, which yield the runtime between episodes. This is a
/// build/backfill batch path, never a hot serve path.
///
/// # Errors
///
/// Returns [`IndexError`] when an episode cannot be read or its series object
/// cannot be written.
pub async fn write_episode_series(
    storage: &Storage,
    dataset: &Dataset,
    episode_indices: &[u32],
) -> Result<u64, IndexError> {
    let dataset_fps = dataset.fps();
    // Materialize every needed data parquet UP FRONT with bounded download
    // concurrency; the per-episode reads below would otherwise download the
    // packed files one at a time on first use.
    let prefetched_files = dataset.prefetch_episode_data(episode_indices).await?;
    tracing::debug!(
        episodes = episode_indices.len(),
        prefetched_files,
        "prefetched episode data parquets for series writing"
    );
    let mut written: u64 = 0;
    for &episode_index in episode_indices {
        let episode_columns = match dataset
            .read_episode_vector_columns(episode_index, &[STATE_COLUMN, ACTION_COLUMN])
            .await
        {
            Ok(columns) => columns,
            // An episode listed by the index but absent from the raw dataset
            // (the index outlived a dataset edit): skip it, mirroring the
            // consistency/embeddings tolerance for such drift.
            Err(pareto_lerobot::LerobotError::EpisodeNotFound { .. }) => {
                tracing::warn!(
                    episode_index,
                    "episode is absent from the raw dataset; skipping its series"
                );
                continue;
            }
            Err(other) => return Err(IndexError::from(other)),
        };
        let state_rows = episode_columns.column(STATE_COLUMN).unwrap_or_default();
        let action_rows = episode_columns.column(ACTION_COLUMN).unwrap_or_default();
        let series = downsample_episode_series(episode_index, state_rows, action_rows, dataset_fps);
        storage
            .put_json(&paths::series_storage_key(episode_index), &series)
            .await?;
        written += 1;
    }
    Ok(written)
}

/// Downsamples one episode's raw per-frame state/action rows to a plot-friendly
/// series (pure, so the downsample math is unit-testable without a dataset).
fn downsample_episode_series(
    episode_index: u32,
    state_rows: &[Vec<f32>],
    action_rows: &[Vec<f32>],
    dataset_fps: f64,
) -> EpisodeSeries {
    let row_count = state_rows.len().max(action_rows.len());
    let stride = series_stride(row_count, dataset_fps);

    let has_state = !state_rows.is_empty();
    let has_action = !action_rows.is_empty();
    let mut timestamps_sec = Vec::new();
    let mut state = Vec::new();
    let mut action = Vec::new();
    let mut frame_index = 0;
    while frame_index < row_count {
        timestamps_sec.push(seconds_for_frame(frame_index, dataset_fps));
        if has_state {
            state.push(state_rows.get(frame_index).cloned().unwrap_or_default());
        }
        if has_action {
            action.push(action_rows.get(frame_index).cloned().unwrap_or_default());
        }
        frame_index += stride;
    }

    EpisodeSeries {
        episode_index,
        fps_series: series_fps(dataset_fps, stride),
        state_dims: state_rows.first().map_or(0, Vec::len),
        action_dims: action_rows.first().map_or(0, Vec::len),
        timestamps_sec,
        state,
        action,
    }
}

/// The frame stride that downsamples `row_count` frames at `dataset_fps` to at
/// most [`TARGET_SERIES_FPS`] Hz and at most [`MAX_SERIES_SAMPLES`] samples.
fn series_stride(row_count: usize, dataset_fps: f64) -> usize {
    if row_count == 0 {
        return 1;
    }
    let fps_stride = if dataset_fps.is_finite() && dataset_fps > TARGET_SERIES_FPS {
        // Round to the nearest integer decimation factor; the timestamps carry
        // the exact sample times regardless.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let rounded = (dataset_fps / TARGET_SERIES_FPS).round() as usize;
        rounded.max(1)
    } else {
        1
    };
    // Even after the fps decimation a very long episode could exceed the sample
    // cap; widen the stride so the count stays within it.
    let cap_stride = row_count.div_ceil(MAX_SERIES_SAMPLES);
    fps_stride.max(cap_stride).max(1)
}

/// The resulting downsampled rate `dataset_fps / stride`, or `0.0` for a
/// degenerate dataset fps.
fn series_fps(dataset_fps: f64, stride: usize) -> f32 {
    if !dataset_fps.is_finite() || dataset_fps <= 0.0 {
        return 0.0;
    }
    // Frame strides are tiny; the cast is exact and the result rounds to f32.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    {
        (dataset_fps / stride as f64) as f32
    }
}

/// Episode-relative timestamp of `frame_index` at `dataset_fps`; a degenerate
/// fps collapses to `0.0` rather than yielding an infinity.
fn seconds_for_frame(frame_index: usize, dataset_fps: f64) -> f32 {
    if !dataset_fps.is_finite() || dataset_fps <= 0.0 {
        return 0.0;
    }
    // Frame indices within one episode fit an f64 mantissa comfortably.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    {
        (frame_index as f64 / dataset_fps) as f32
    }
}

#[cfg(test)]
mod tests {
    // Synthetic frame values are tiny integers; the i32 -> f32 casts are exact.
    #![allow(clippy::cast_precision_loss)]

    use super::*;

    #[test]
    fn a_slow_episode_keeps_every_frame() {
        // 5 fps is below the 10 Hz target, so no decimation: stride 1.
        let state: Vec<Vec<f32>> = (0..20).map(|frame| vec![frame as f32]).collect();
        let series = downsample_episode_series(3, &state, &[], 5.0);
        assert_eq!(series.episode_index, 3);
        assert_eq!(series.timestamps_sec.len(), 20);
        assert_eq!(series.state.len(), 20);
        assert_eq!(series.state_dims, 1);
        assert_eq!(series.action_dims, 0);
        assert!(series.action.is_empty());
        assert!((series.fps_series - 5.0).abs() < 1e-6);
        // Timestamps advance at 1/fps.
        assert!((series.timestamps_sec[1] - 0.2).abs() < 1e-6);
    }

    #[test]
    fn a_fast_episode_is_decimated_to_the_target_rate() {
        // 30 fps -> stride round(30/10) = 3 -> ~10 Hz.
        let action: Vec<Vec<f32>> = (0..300).map(|frame| vec![frame as f32, 0.0]).collect();
        let series = downsample_episode_series(0, &[], &action, 30.0);
        assert_eq!(series.action_dims, 2);
        assert_eq!(series.state_dims, 0);
        assert_eq!(series.action.len(), 100, "300 frames at stride 3");
        assert!((series.fps_series - 10.0).abs() < 1e-6);
        // The first two samples are frames 0 and 3.
        assert!((series.action[1][0] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn a_long_episode_is_capped_at_the_sample_ceiling() {
        // 100k frames at 10 fps: the fps stride is 1, so only the sample cap
        // keeps the series small.
        let action: Vec<Vec<f32>> = vec![vec![1.0]; 100_000];
        let series = downsample_episode_series(0, &[], &action, 10.0);
        assert!(
            series.action.len() <= MAX_SERIES_SAMPLES,
            "capped to {MAX_SERIES_SAMPLES}, got {}",
            series.action.len()
        );
        assert_eq!(series.timestamps_sec.len(), series.action.len());
    }

    #[test]
    fn a_dataset_without_state_or_action_yields_an_empty_series() {
        let series = downsample_episode_series(7, &[], &[], 30.0);
        assert_eq!(series.state_dims, 0);
        assert_eq!(series.action_dims, 0);
        assert!(series.timestamps_sec.is_empty());
        assert!(series.state.is_empty());
        assert!(series.action.is_empty());
    }

    #[test]
    fn state_and_action_are_captured_together_on_one_playhead() {
        let state: Vec<Vec<f32>> = (0..10).map(|frame| vec![frame as f32]).collect();
        let action: Vec<Vec<f32>> = (0..10).map(|frame| vec![frame as f32 * 2.0]).collect();
        let series = downsample_episode_series(1, &state, &action, 5.0);
        assert_eq!(series.timestamps_sec.len(), series.state.len());
        assert_eq!(series.timestamps_sec.len(), series.action.len());
        assert_eq!(series.state_dims, 1);
        assert_eq!(series.action_dims, 1);
    }

    #[test]
    fn a_degenerate_fps_collapses_timestamps_to_zero() {
        let action: Vec<Vec<f32>> = vec![vec![1.0]; 4];
        let series = downsample_episode_series(0, &[], &action, 0.0);
        assert!((series.fps_series - 0.0).abs() < f32::EPSILON);
        assert!(
            series
                .timestamps_sec
                .iter()
                .all(|&t| t.abs() < f32::EPSILON)
        );
    }

    #[test]
    fn series_round_trips_through_json() {
        let action: Vec<Vec<f32>> = (0..6).map(|frame| vec![frame as f32]).collect();
        let series = downsample_episode_series(2, &[], &action, 5.0);
        let bytes = serde_json::to_vec(&series).unwrap();
        let parsed: EpisodeSeries = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(parsed, series);
    }
}
