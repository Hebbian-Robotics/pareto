//! Query-free representative frame selection for episode cards.
//!
//! Builds materialize these references into episode metadata. Serving reads
//! only that sidecar and never scans the remote frames table. The table-level
//! selector is the ingest source of the materialized filmstrip. These frames
//! are neutral timeline previews, not search evidence.

use std::collections::BTreeMap;

use arrow_array::{Array as _, Float32Array, Int64Array, StringArray};
use futures::TryStreamExt as _;
use lancedb::query::{ExecutableQuery as _, QueryBase as _, Select};

use crate::{IndexError, OpenedIndex, RepresentativePreviewFrame};

const REQUIRED_PREVIEW_FRAME_COLUMNS: [&str; 5] = [
    "frame_id",
    "episode_index",
    "camera",
    "t_sec",
    "frame_index",
];

/// Loads materialized representative frames for several episodes.
/// `first_camera_by_episode` is authoritative: rows from every other camera
/// are ignored so cards do not mix viewpoints.
#[must_use]
pub fn representative_preview_frames_by_episode(
    index: &OpenedIndex,
    first_camera_by_episode: &BTreeMap<u32, String>,
    maximum_frames_per_episode: usize,
) -> BTreeMap<u32, Vec<RepresentativePreviewFrame>> {
    if first_camera_by_episode.is_empty() || maximum_frames_per_episode == 0 {
        return BTreeMap::new();
    }

    first_camera_by_episode
        .iter()
        .filter_map(|(episode_index, first_camera)| {
            let episode_metadata = index.episode_meta(*episode_index)?;
            let representative_preview_frames = episode_metadata
                .representative_preview_frames_for(first_camera)
                .iter()
                .take(maximum_frames_per_episode)
                .cloned()
                .collect();
            Some((*episode_index, representative_preview_frames))
        })
        .collect()
}

/// Table-level implementation the ingest build materializes from.
///
/// # Errors
///
/// Returns [`IndexError`] when the table query or its typed column decoding fails.
pub async fn representative_preview_frames_by_episode_from_table(
    frames_table: &lancedb::Table,
    first_camera_by_episode: &BTreeMap<u32, String>,
    maximum_frames_per_episode: usize,
) -> Result<BTreeMap<u32, Vec<RepresentativePreviewFrame>>, IndexError> {
    if first_camera_by_episode.is_empty() || maximum_frames_per_episode == 0 {
        return Ok(BTreeMap::new());
    }

    let frames_table_schema = frames_table.schema().await?;
    if REQUIRED_PREVIEW_FRAME_COLUMNS
        .iter()
        .any(|column_name| frames_table_schema.field_with_name(column_name).is_err())
    {
        tracing::warn!(
            "frames table lacks columns needed for representative episode previews; returning no previews"
        );
        return Ok(BTreeMap::new());
    }

    let episode_and_camera_filter = preview_frame_filter(first_camera_by_episode);
    let mut frame_batches = frames_table
        .query()
        .only_if(episode_and_camera_filter)
        .select(Select::Columns(
            REQUIRED_PREVIEW_FRAME_COLUMNS
                .iter()
                .map(|column_name| (*column_name).to_owned())
                .collect(),
        ))
        .execute()
        .await?;

    let mut candidate_frames_by_episode: BTreeMap<u32, Vec<RepresentativePreviewFrame>> =
        BTreeMap::new();
    while let Some(frame_batch) = frame_batches.try_next().await? {
        let frame_ids = require_string_column(&frame_batch, "frame_id")?;
        let episode_indices = require_int64_column(&frame_batch, "episode_index")?;
        let cameras = require_string_column(&frame_batch, "camera")?;
        let timestamps = require_float32_column(&frame_batch, "t_sec")?;
        let frame_indices = require_int64_column(&frame_batch, "frame_index")?;

        for row_index in 0..frame_batch.num_rows() {
            let Ok(episode_index) = u32::try_from(episode_indices.value(row_index)) else {
                continue;
            };
            let Some(first_camera) = first_camera_by_episode.get(&episode_index) else {
                continue;
            };
            if cameras.value(row_index) != first_camera {
                continue;
            }
            candidate_frames_by_episode
                .entry(episode_index)
                .or_default()
                .push(RepresentativePreviewFrame {
                    frame_id: frame_ids.value(row_index).to_owned(),
                    camera: cameras.value(row_index).to_owned(),
                    t_sec: timestamps.value(row_index),
                    frame_index: frame_indices.value(row_index),
                });
        }
    }

    for candidate_frames in candidate_frames_by_episode.values_mut() {
        candidate_frames.sort_unstable_by(|left_frame, right_frame| {
            left_frame
                .t_sec
                .total_cmp(&right_frame.t_sec)
                .then_with(|| left_frame.frame_index.cmp(&right_frame.frame_index))
                .then_with(|| left_frame.frame_id.cmp(&right_frame.frame_id))
        });
        *candidate_frames = evenly_sample_chronological_frames(
            std::mem::take(candidate_frames),
            maximum_frames_per_episode,
        );
    }

    Ok(candidate_frames_by_episode)
}

fn preview_frame_filter(first_camera_by_episode: &BTreeMap<u32, String>) -> String {
    let mut episode_indices_by_camera: BTreeMap<&str, Vec<u32>> = BTreeMap::new();
    for (episode_index, first_camera) in first_camera_by_episode {
        episode_indices_by_camera
            .entry(first_camera)
            .or_default()
            .push(*episode_index);
    }
    episode_indices_by_camera
        .into_iter()
        .map(|(first_camera, episode_indices)| {
            let escaped_camera = first_camera.replace('\'', "''");
            let episode_filter_list = episode_indices
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            format!("(camera = '{escaped_camera}' AND episode_index IN ({episode_filter_list}))")
        })
        .collect::<Vec<_>>()
        .join(" OR ")
}

fn evenly_sample_chronological_frames(
    chronological_frames: Vec<RepresentativePreviewFrame>,
    maximum_frame_count: usize,
) -> Vec<RepresentativePreviewFrame> {
    if chronological_frames.len() <= maximum_frame_count {
        return chronological_frames;
    }
    if maximum_frame_count == 0 {
        return Vec::new();
    }
    if maximum_frame_count == 1 {
        return chronological_frames.into_iter().take(1).collect();
    }

    let last_frame_position = chronological_frames.len() - 1;
    let last_sample_position = maximum_frame_count - 1;
    let selected_positions: Vec<usize> = (0..maximum_frame_count)
        .map(|sample_position| {
            let scaled_position = sample_position.saturating_mul(last_frame_position);
            (scaled_position + last_sample_position / 2) / last_sample_position
        })
        .collect();
    chronological_frames
        .into_iter()
        .enumerate()
        .filter_map(|(frame_position, frame)| {
            selected_positions
                .binary_search(&frame_position)
                .is_ok()
                .then_some(frame)
        })
        .collect()
}

fn require_string_column<'batch>(
    batch: &'batch arrow_array::RecordBatch,
    column_name: &str,
) -> Result<&'batch StringArray, IndexError> {
    batch
        .column_by_name(column_name)
        .and_then(|column| column.as_any().downcast_ref::<StringArray>())
        .ok_or_else(|| preview_frame_decode_error(column_name, "utf8"))
}

fn require_int64_column<'batch>(
    batch: &'batch arrow_array::RecordBatch,
    column_name: &str,
) -> Result<&'batch Int64Array, IndexError> {
    batch
        .column_by_name(column_name)
        .and_then(|column| column.as_any().downcast_ref::<Int64Array>())
        .ok_or_else(|| preview_frame_decode_error(column_name, "int64"))
}

fn require_float32_column<'batch>(
    batch: &'batch arrow_array::RecordBatch,
    column_name: &str,
) -> Result<&'batch Float32Array, IndexError> {
    batch
        .column_by_name(column_name)
        .and_then(|column| column.as_any().downcast_ref::<Float32Array>())
        .ok_or_else(|| preview_frame_decode_error(column_name, "float32"))
}

fn preview_frame_decode_error(column_name: &str, expected_type: &str) -> IndexError {
    IndexError::Arrow(arrow_schema::ArrowError::InvalidArgumentError(format!(
        "preview frame column {column_name:?} is not {expected_type}"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn preview_frame(frame_index: i64) -> RepresentativePreviewFrame {
        RepresentativePreviewFrame {
            frame_id: format!("frame-{frame_index}"),
            camera: "observation.images.front".to_owned(),
            t_sec: 0.0,
            frame_index,
        }
    }

    #[test]
    fn representative_selection_spans_the_whole_episode_in_chronological_order() {
        let chronological_frames = (0..11).map(preview_frame).collect();

        let selected_frames = evenly_sample_chronological_frames(chronological_frames, 5);

        let selected_frame_indices: Vec<i64> = selected_frames
            .iter()
            .map(|frame| frame.frame_index)
            .collect();
        assert_eq!(selected_frame_indices, vec![0, 3, 5, 8, 10]);
    }

    #[test]
    fn representative_selection_preserves_every_frame_when_five_or_fewer_exist() {
        let chronological_frames: Vec<RepresentativePreviewFrame> =
            (0..4).map(preview_frame).collect();

        let selected_frames = evenly_sample_chronological_frames(chronological_frames.clone(), 5);

        assert_eq!(selected_frames, chronological_frames);
    }
}
