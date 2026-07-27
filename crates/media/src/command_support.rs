//! Shared plumbing for driving ffmpeg child processes.

use std::collections::VecDeque;
use std::path::Path;

use ffmpeg_sidecar::child::FfmpegChild;
use ffmpeg_sidecar::command::FfmpegCommand;
use ffmpeg_sidecar::event::{FfmpegEvent, LogLevel};

use crate::error::MediaError;

/// How many log lines to retain for error reporting.
const LOG_TAIL_LINE_LIMIT: usize = 20;

/// Convert a path to UTF-8 for ffmpeg's argv, rejecting non-UTF-8 paths.
pub(crate) fn path_as_utf8<'path>(
    path: &'path Path,
    context: &str,
) -> Result<&'path str, MediaError> {
    path.to_str().ok_or_else(|| MediaError::InvalidArguments {
        detail: format!("{context}: path is not valid UTF-8: {}", path.display()),
    })
}

/// Validate a `[start_sec, end_sec)` span before handing it to ffmpeg.
pub(crate) fn validate_time_span(
    start_sec: f64,
    end_sec: f64,
    context: &str,
) -> Result<(), MediaError> {
    if !start_sec.is_finite() || !end_sec.is_finite() || start_sec < 0.0 || end_sec <= start_sec {
        return Err(MediaError::InvalidArguments {
            detail: format!(
                "{context}: time span [{start_sec}, {end_sec}) must be finite, non-negative, \
                 and non-empty"
            ),
        });
    }
    Ok(())
}

/// Build an [`FfmpegCommand`] that reads ONLY the input window
/// `[start_sec, start_sec + span_sec)` of `video`: it emits `-ss <start>` and
/// `-t <span>` BEFORE `-i`, so ffmpeg reads exactly that span of INPUT.
///
/// Argument PLACEMENT is the point. An output-side `-t` (after `-i`) bounds the
/// produced stream, but a filter that must consume its whole input before
/// emitting anything — notably `reverse` — would then buffer from the seek
/// point all the way to EOF (the rest of a multi-episode source file), spiking
/// memory to tens of GB. Bounding the INPUT keeps such a filter to the window.
/// This is the required primitive for a buffering-filter decode, and a safe
/// default for any bounded-range read; callers then chain filters/output on the
/// returned command.
///
/// `video` must already be a validated UTF-8 path ([`path_as_utf8`]) and the
/// span a validated non-empty range ([`validate_time_span`]).
pub(crate) fn ffmpeg_input_window(video: &str, start_sec: f64, span_sec: f64) -> FfmpegCommand {
    let mut command = FfmpegCommand::new();
    // -ss and -t BEFORE .input(): input-side seek + input-duration limit.
    command
        .seek(format!("{start_sec}"))
        .duration(format!("{span_sec}"))
        .input(video);
    command
}

/// Drain a file-output ffmpeg child's events and fail on real errors.
///
/// `iter().filter_errors()` is unusable here because the sidecar's stdout
/// reader emits a spurious
/// `FfmpegEvent::Error("No streams found")` for every command whose output is
/// a file rather than stdout. Only `Log(Error | Fatal)` events plus the
/// process exit status indicate genuine failure. The iterator must be drained
/// fully before `wait()` or the child can block on the bounded event channel.
pub(crate) fn wait_checking_log_errors(
    child: &mut FfmpegChild,
    context: &str,
) -> Result<(), MediaError> {
    let event_iterator = match child.iter() {
        Ok(event_iterator) => event_iterator,
        Err(iterator_error) => {
            // Reap the child before bailing: returning early without a
            // `wait()` would leak a still-running ffmpeg (and a zombie once
            // it exits). Kill first so the wait cannot block on a process
            // whose stderr nobody drains.
            let _ = child.kill();
            let _ = child.wait();
            return Err(MediaError::CommandFailed {
                context: context.to_string(),
                log_tail: format!("failed to read ffmpeg events: {iterator_error}"),
            });
        }
    };

    let mut error_log_lines: VecDeque<String> = VecDeque::new();
    let mut recent_log_lines: VecDeque<String> = VecDeque::new();
    for event in event_iterator {
        match event {
            FfmpegEvent::Log(LogLevel::Error | LogLevel::Fatal, message) => {
                push_bounded(&mut error_log_lines, message);
            }
            FfmpegEvent::Log(_, message) => {
                push_bounded(&mut recent_log_lines, message);
            }
            _ => {}
        }
    }

    let exit_status = child.wait()?;
    if exit_status.success() && error_log_lines.is_empty() {
        return Ok(());
    }

    let reported_lines = if error_log_lines.is_empty() {
        recent_log_lines
    } else {
        error_log_lines
    };
    let joined_log_tail = reported_lines.into_iter().collect::<Vec<_>>().join(" | ");
    Err(MediaError::CommandFailed {
        context: context.to_string(),
        log_tail: format!("exit status {exit_status}; {joined_log_tail}"),
    })
}

fn push_bounded(lines: &mut VecDeque<String>, line: String) {
    if lines.len() == LOG_TAIL_LINE_LIMIT {
        lines.pop_front();
    }
    lines.push_back(line);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_as_utf8_accepts_normal_paths() {
        let utf8_text = path_as_utf8(Path::new("/tmp/video.mp4"), "test").expect("valid path");
        assert_eq!(utf8_text, "/tmp/video.mp4");
    }

    #[cfg(unix)]
    #[test]
    fn path_as_utf8_rejects_non_utf8_paths() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        let non_utf8_path = Path::new(OsStr::from_bytes(b"/tmp/\xFF\xFEvideo.mp4"));
        let rejection = path_as_utf8(non_utf8_path, "test");
        assert!(matches!(
            rejection,
            Err(MediaError::InvalidArguments { .. })
        ));
    }

    #[test]
    fn validate_time_span_rejects_bad_spans() {
        assert!(validate_time_span(0.0, 10.0, "test").is_ok());
        assert!(validate_time_span(5.0, 5.0, "test").is_err());
        assert!(validate_time_span(6.0, 5.0, "test").is_err());
        assert!(validate_time_span(-1.0, 5.0, "test").is_err());
        assert!(validate_time_span(f64::NAN, 5.0, "test").is_err());
        assert!(validate_time_span(0.0, f64::INFINITY, "test").is_err());
    }

    #[test]
    fn push_bounded_caps_retained_lines() {
        let mut lines = VecDeque::new();
        for line_number in 0..(LOG_TAIL_LINE_LIMIT + 5) {
            push_bounded(&mut lines, format!("line {line_number}"));
        }
        assert_eq!(lines.len(), LOG_TAIL_LINE_LIMIT);
        assert_eq!(lines.front().map(String::as_str), Some("line 5"));
    }
}
