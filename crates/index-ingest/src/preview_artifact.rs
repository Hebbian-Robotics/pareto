//! Shared preview-artifact media operations used by ingest and deferred repair.

use std::path::Path;

use crate::error::IndexError;

/// Stream-copies one source-resolution preview into a temporary file and
/// returns its bytes. Callers own storage naming and metadata publication.
///
/// # Errors
///
/// Returns [`IndexError`] when the media segment cannot be copied or read.
pub fn copy_native_preview_bytes(
    segment_file: &Path,
    from_timestamp: f64,
    to_timestamp: f64,
    source_height: u32,
) -> Result<Vec<u8>, IndexError> {
    let temp_dir = tempfile::tempdir().map_err(|source| IndexError::Io {
        path: std::env::temp_dir(),
        source,
    })?;
    let rendition_path = temp_dir
        .path()
        .join(format!("preview-{source_height}p.mp4"));
    pareto_media::copy_clip_range(segment_file, from_timestamp, to_timestamp, &rendition_path)?;
    std::fs::read(&rendition_path).map_err(|source| IndexError::Io {
        path: rendition_path,
        source,
    })
}
