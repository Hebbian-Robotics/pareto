use std::io;

/// Errors produced by the `pareto-media` ffmpeg wrapper.
#[derive(Debug, thiserror::Error)]
pub enum MediaError {
    /// ffmpeg could not be located or auto-downloaded on this machine.
    #[error("ffmpeg unavailable: {detail}")]
    FfmpegUnavailable {
        /// Human-readable reason (e.g. the download error).
        detail: String,
    },

    /// An ffmpeg invocation exited non-zero or logged error/fatal lines.
    #[error("ffmpeg command failed ({context}): {log_tail}")]
    CommandFailed {
        /// Which operation was running (e.g. `extract_clip_h264`).
        context: String,
        /// The last error-level (or, failing that, most recent) log lines.
        log_tail: String,
    },

    /// Probing a media file (ffprobe JSON or ffmpeg stderr parsing) failed.
    #[error("probe failed: {detail}")]
    Probe {
        /// Human-readable reason.
        detail: String,
    },

    /// Filesystem or process I/O around an ffmpeg invocation failed.
    #[error("media io error: {0}")]
    Io(#[from] io::Error),

    /// The ffmpeg command succeeded but produced no usable output.
    #[error("ffmpeg produced no output ({context})")]
    EmptyOutput {
        /// Which operation produced nothing.
        context: String,
    },

    /// Caller-supplied arguments were rejected before ffmpeg was invoked.
    #[error("invalid media arguments: {detail}")]
    InvalidArguments {
        /// Which argument was invalid and why.
        detail: String,
    },
}
