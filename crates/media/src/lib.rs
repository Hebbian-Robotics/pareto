//! Synchronous ffmpeg wrapper for pareto: preview-clip extraction, segment
//! concatenation, and probing, all backed by
//! [ffmpeg-sidecar](https://crates.io/crates/ffmpeg-sidecar)'s auto-downloaded
//! static ffmpeg build. Embedding-frame sampling is NOT here: it lives in the
//! GPU decode sidecar (`services/gpu-decode`), which index builds require.
//!
//! Every function in this crate BLOCKS the calling thread while an ffmpeg
//! child process runs. Callers on an async runtime must wrap calls in
//! `tokio::task::spawn_blocking` (or equivalent).

mod clip;
mod command_support;
mod error;
mod preview_ladder;
mod probe;
mod sample;
mod setup;

pub use clip::{
    ConcatSegment, concat_segments_h264, copy_clip_range, extract_clip_h264,
    extract_depth_preview_ladder, extract_preview_ladder,
};
pub use error::MediaError;
pub use preview_ladder::{PreviewLadderError, PreviewRungHeights};
pub use probe::{VideoInfo, probe, probe_max_keyframe_interval_sec};
pub use sample::FrameSample;
pub use setup::{ensure_ffmpeg, ffmpeg_version};
