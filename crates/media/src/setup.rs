use std::sync::{Mutex, OnceLock, PoisonError};

use crate::error::MediaError;

static FFMPEG_READY: OnceLock<()> = OnceLock::new();
static FFMPEG_SETUP_LOCK: Mutex<()> = Mutex::new(());

/// Ensure a working ffmpeg binary is available, auto-downloading the static
/// build (ffmpeg 7.0.2-static on Linux) next to the current executable when
/// neither a sidecar binary nor a system ffmpeg is present. Idempotent:
/// success is cached in a [`std::sync::OnceLock`] so subsequent calls are
/// free; a failed download is NOT cached, so transient network errors can be
/// retried by calling again.
///
/// This function blocks the calling thread (possibly for a multi-megabyte
/// download on first run). On an async runtime, wrap it in
/// `tokio::task::spawn_blocking`.
///
/// # Errors
///
/// Returns [`MediaError::FfmpegUnavailable`] when the platform is unsupported
/// or the download/unpack fails.
pub fn ensure_ffmpeg() -> Result<(), MediaError> {
    if FFMPEG_READY.get().is_some() {
        return Ok(());
    }
    // Serialize concurrent first-time callers so only one thread performs the
    // download/unpack; everyone else waits and then sees the cached success.
    let _setup_guard = FFMPEG_SETUP_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if FFMPEG_READY.get().is_some() {
        return Ok(());
    }
    ffmpeg_sidecar::download::auto_download().map_err(|download_error| {
        MediaError::FfmpegUnavailable {
            detail: download_error.to_string(),
        }
    })?;
    tracing::info!(
        ffmpeg_path = %ffmpeg_sidecar::paths::ffmpeg_path().display(),
        ffprobe_available = ffmpeg_sidecar::ffprobe::ffprobe_is_installed(),
        "ffmpeg ready"
    );
    let _ = FFMPEG_READY.set(());
    Ok(())
}

/// Report the version string of the resolved ffmpeg binary (e.g.
/// `"7.0.2-static"`), for diagnostics. Calls [`ensure_ffmpeg`] first.
///
/// This function blocks the calling thread (spawns an ffmpeg process). On an
/// async runtime, wrap it in `tokio::task::spawn_blocking`.
///
/// # Errors
///
/// Returns [`MediaError::FfmpegUnavailable`] when ffmpeg cannot be set up or
/// the version query fails.
pub fn ffmpeg_version() -> Result<String, MediaError> {
    ensure_ffmpeg()?;
    ffmpeg_sidecar::version::ffmpeg_version().map_err(|version_error| {
        MediaError::FfmpegUnavailable {
            detail: format!("failed to query ffmpeg version: {version_error}"),
        }
    })
}
