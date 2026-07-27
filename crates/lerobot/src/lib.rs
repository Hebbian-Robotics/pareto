//! Reader and subset export writer for `LeRobot` v3 datasets.
//!
//! A v3 dataset concatenates all episodes into shared parquet and mp4 files:
//! `meta/info.json` describes the dataset, `meta/episodes/chunk-*/file-*.parquet`
//! maps each episode to its row range in the data parquet and its timestamp
//! range in each camera's video file.
//!
//! [`Dataset::open`] reads that metadata; [`export_subset`] writes a selection
//! of episodes back out as a new, re-indexed v3 dataset, delegating video
//! cutting to a [`VideoSegmentWriter`] implementation supplied by the caller.

mod columns;
mod dataset;
mod error;
mod export;
mod info;
mod path_template;
mod source;
mod vector_columns;

pub use dataset::{Dataset, DatasetOpenProgress, Episode, EpisodeAnnotation, VideoSegment};
pub use error::{ExportDestinationProblem, LerobotError};
pub use export::{
    CameraVideoWriteResult, EXPORT_STAGING_OWNERSHIP_MANIFEST_FILE_NAME, ExportEpisodes,
    ExportInputsMaterialized, ExportRangePlacement, ExportReport, SourceSegment, TimestampRange,
    VideoSegmentWriter, WrittenVideo, export_episode_range_preserving_packed_videos, export_subset,
    export_subset_preserving_packed_videos, write_packed_subset_info_json,
};
pub use info::{DatasetInfo, FeatureDtype, FeatureSpec, VideoFeatureKind};
pub use source::{DatasetSource, ObjectStoreDatasetSource};
pub use vector_columns::{
    EpisodeVectorColumn, EpisodeVectorColumns, read_episodes_vector_columns_from_file,
};

/// Converts a frame count to seconds, returning zero for an invalid frame rate.
#[must_use]
pub fn frame_count_duration_secs(frame_count: u64, frames_per_second: f64) -> f64 {
    if !frames_per_second.is_finite() || frames_per_second <= 0.0 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let frame_count = frame_count as f64;
    frame_count / frames_per_second
}

/// Opens a dataset root stored as a local path or object-store URI.
///
/// # Errors
///
/// Returns [`LerobotError`] when the path cannot be parsed as a dataset source
/// or the dataset metadata cannot be opened.
pub async fn open_registered_dataset(
    dataset_root: &std::path::Path,
    gcs_auth: &pareto_storage::GcsAuth,
) -> Result<Dataset, LerobotError> {
    open_registered_dataset_with_progress(dataset_root, gcs_auth, |_| {}).await
}

/// Opens a registered dataset while reporting concrete metadata acquisition
/// and parse progress.
///
/// # Errors
///
/// As [`open_registered_dataset`].
pub async fn open_registered_dataset_with_progress<ReportProgress>(
    dataset_root: &std::path::Path,
    gcs_auth: &pareto_storage::GcsAuth,
    report_progress: ReportProgress,
) -> Result<Dataset, LerobotError>
where
    ReportProgress: Fn(DatasetOpenProgress) + Send + Sync + 'static,
{
    let source_text = dataset_root.to_string_lossy();
    let source = DatasetSource::parse(&source_text, gcs_auth)?;
    Dataset::open_source_with_progress(&source, report_progress).await
}
