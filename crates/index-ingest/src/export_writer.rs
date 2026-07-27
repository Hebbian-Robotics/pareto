use std::path::Path;

use pareto_lerobot::{
    CameraVideoWriteResult, SourceSegment, TimestampRange, VideoSegmentWriter, WrittenVideo,
};
use pareto_media::ConcatSegment;

const DEFAULT_EXPORT_VIDEO_HEIGHT: u32 = 480;

/// h264 CRF for exported dataset videos. Exports favor fidelity to the source
/// over file size, so this stays at the historical preview-quality default
/// rather than the lower (higher-quality) rate previews now use.
const EXPORT_VIDEO_CRF: u32 = 28;

/// The real [`VideoSegmentWriter`] used for dataset exports: re-encodes each
/// source segment to h264 and concatenates them via
/// [`pareto_media::concat_segments_h264`].
///
/// Like everything in `pareto-media`, writing BLOCKS the calling thread while
/// ffmpeg runs; on an async runtime wrap the whole
/// [`pareto_lerobot::export_subset`] call in `tokio::task::spawn_blocking`.
#[derive(Debug, Clone, Copy)]
pub struct MediaVideoSegmentWriter {
    output_height: u32,
}

impl MediaVideoSegmentWriter {
    /// Creates a writer producing videos of the given height (width follows
    /// the source aspect ratio). `output_height` must be EVEN (yuv420p chroma
    /// subsampling); odd values are rejected by `pareto-media` at write time.
    #[must_use]
    pub fn new(output_height: u32) -> Self {
        Self { output_height }
    }
}

impl Default for MediaVideoSegmentWriter {
    /// Defaults to 480 pixels tall, matching the fixture dataset's native
    /// 640x480 resolution.
    fn default() -> Self {
        Self::new(DEFAULT_EXPORT_VIDEO_HEIGHT)
    }
}

impl VideoSegmentWriter for MediaVideoSegmentWriter {
    fn write_camera_video(
        &self,
        camera: &str,
        segments: &[SourceSegment],
        dest_mp4: &Path,
    ) -> Result<CameraVideoWriteResult, Box<dyn std::error::Error + Send + Sync>> {
        tracing::info!(
            camera,
            segment_count = segments.len(),
            output_height = self.output_height,
            dest = %dest_mp4.display(),
            "re-encoding and concatenating export video"
        );
        let concat_segments: Vec<ConcatSegment> = segments
            .iter()
            .map(|segment| ConcatSegment {
                file: segment.file.clone(),
                from_timestamp: segment.from_timestamp,
                to_timestamp: segment.to_timestamp,
            })
            .collect();
        let output_ranges = pareto_media::concat_segments_h264(
            &concat_segments,
            self.output_height,
            EXPORT_VIDEO_CRF,
            dest_mp4,
        )?;
        let segment_ranges = output_ranges
            .into_iter()
            .map(|(from_timestamp, to_timestamp)| TimestampRange {
                from_timestamp,
                to_timestamp,
            })
            .collect();
        // Probe the file that was actually written instead of predicting the
        // encoder's output: the export patches info.json from this report.
        let written_video_facts = pareto_media::probe(dest_mp4)?;
        Ok(CameraVideoWriteResult {
            segment_ranges,
            written_video: WrittenVideo {
                codec: written_video_facts.codec,
                width: written_video_facts.width,
                height: written_video_facts.height,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_height_is_480_and_even() {
        let writer = MediaVideoSegmentWriter::default();
        assert_eq!(writer.output_height, 480);
        assert!(writer.output_height.is_multiple_of(2));
    }

    #[test]
    fn new_stores_the_requested_height() {
        let writer = MediaVideoSegmentWriter::new(360);
        assert_eq!(writer.output_height, 360);
    }
}
