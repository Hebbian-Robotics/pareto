use std::path::Path;
use std::process::Command;

use ffmpeg_sidecar::child::FfmpegChild;
use ffmpeg_sidecar::command::FfmpegCommand;
use ffmpeg_sidecar::metadata::FfmpegMetadata;
use serde::{Deserialize, Serialize};

use crate::command_support::path_as_utf8;
use crate::error::MediaError;
use crate::setup::ensure_ffmpeg;

/// Basic facts about the first video stream of a media file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoInfo {
    /// Container duration in seconds.
    pub duration_sec: f64,
    /// Codec name of the first video stream, e.g. `"h264"` or `"av1"`.
    pub codec: String,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Average frame rate in frames per second.
    pub fps: f64,
}

/// Probe a video file's duration, codec, resolution, and frame rate.
///
/// Uses ffprobe's JSON output when the ffprobe binary is available (the Linux
/// static bundle ships it), and falls back to parsing ffmpeg's own stderr
/// metadata otherwise (macOS evermeet bundles are ffmpeg-only).
///
/// This function blocks the calling thread (spawns an ffprobe/ffmpeg
/// process). On an async runtime, wrap it in `tokio::task::spawn_blocking`.
///
/// # Errors
///
/// Returns [`MediaError::FfmpegUnavailable`] when ffmpeg cannot be set up,
/// and [`MediaError::Probe`] when the file cannot be probed or the probe
/// output cannot be parsed.
pub fn probe(video: &Path) -> Result<VideoInfo, MediaError> {
    ensure_ffmpeg()?;
    if ffmpeg_sidecar::ffprobe::ffprobe_is_installed() {
        probe_with_ffprobe_json(video)
    } else {
        probe_with_ffmpeg_stderr(video)
    }
}

/// Probe the largest gap, in seconds, between consecutive KEYFRAMES within the
/// first `window_sec` of `video`'s first video stream. This is the signal for
/// whether a source can be stream-copied into episode previews (see
/// [`crate::copy_clip_range`]): a `-ss/-c copy` sub-range starts at the keyframe
/// at or before the requested time, so a small max gap means the copy begins
/// within one gap of the target — tight enough to skip re-encoding for
/// alignment. A long-GOP source returns a large gap and should be re-encoded.
///
/// Reads only frame-packet flags over a BOUNDED interval (`-read_intervals
/// %+window`), so the cost is independent of clip length (~0.1s). Returns
/// [`f64::INFINITY`] when fewer than two keyframes fall in the window (a single
/// leading keyframe implies a GOP at least `window_sec` long) or when ffprobe
/// is unavailable — either way the caller then re-encodes, the safe default.
///
/// This function blocks the calling thread (spawns an ffprobe process). On an
/// async runtime, wrap it in `tokio::task::spawn_blocking`.
///
/// # Errors
///
/// Returns [`MediaError::FfmpegUnavailable`] when ffmpeg cannot be set up and
/// [`MediaError::Probe`] when ffprobe exits non-zero.
pub fn probe_max_keyframe_interval_sec(video: &Path, window_sec: f64) -> Result<f64, MediaError> {
    ensure_ffmpeg()?;
    // The stderr-only fallback bundles no ffprobe; without it we cannot cheaply
    // read keyframe flags, so report "sparse" and let the caller re-encode.
    if !ffmpeg_sidecar::ffprobe::ffprobe_is_installed() {
        return Ok(f64::INFINITY);
    }
    let video_path_text = path_as_utf8(video, "probe_max_keyframe_interval_sec")?;
    let probe_output = Command::new(ffmpeg_sidecar::ffprobe::ffprobe_path())
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-read_intervals",
            &format!("%+{window_sec}"),
            "-show_entries",
            "frame=key_frame,best_effort_timestamp_time",
            "-of",
            "csv=p=0",
            video_path_text,
        ])
        .output()?;
    if !probe_output.status.success() {
        return Err(MediaError::Probe {
            detail: format!(
                "ffprobe (keyframe scan) exited with {}: {}",
                probe_output.status,
                String::from_utf8_lossy(&probe_output.stderr).trim()
            ),
        });
    }
    Ok(max_keyframe_gap_from_csv(&String::from_utf8_lossy(
        &probe_output.stdout,
    )))
}

/// Parse ffprobe `frame=key_frame,best_effort_timestamp_time` CSV rows (e.g.
/// `1,0.000000`) and return the largest gap between consecutive KEYFRAME
/// timestamps. Rows that are not keyframes (`key_frame != 1`) or whose
/// timestamp is missing/`N/A` are ignored. Returns [`f64::INFINITY`] when fewer
/// than two usable keyframe timestamps are present.
fn max_keyframe_gap_from_csv(csv_text: &str) -> f64 {
    let mut csv_reader = csv::ReaderBuilder::new()
        .has_headers(false)
        .trim(csv::Trim::All)
        .from_reader(csv_text.as_bytes());
    let mut keyframe_timestamps: Vec<f64> = csv_reader
        .deserialize::<(u8, String)>()
        .filter_map(Result::ok)
        .filter_map(|(key_frame_flag, timestamp_text)| {
            (key_frame_flag == 1)
                .then(|| timestamp_text.parse::<f64>().ok())
                .flatten()
        })
        .collect();
    if keyframe_timestamps.len() < 2 {
        return f64::INFINITY;
    }
    keyframe_timestamps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    keyframe_timestamps
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .fold(0.0_f64, f64::max)
}

/// Shape of the ffprobe `-of json` output we request. ffprobe encodes some
/// numeric values (notably `format.duration`) as JSON strings.
#[derive(Deserialize)]
struct FfprobeJsonOutput {
    format: Option<FfprobeJsonFormat>,
    #[serde(default)]
    streams: Vec<FfprobeJsonStream>,
}

#[derive(Deserialize)]
struct FfprobeJsonFormat {
    duration: Option<String>,
}

#[derive(Deserialize)]
struct FfprobeJsonStream {
    codec_name: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    avg_frame_rate: Option<String>,
    r_frame_rate: Option<String>,
}

fn probe_with_ffprobe_json(video: &Path) -> Result<VideoInfo, MediaError> {
    let video_path_text = path_as_utf8(video, "probe")?;
    let probe_output = Command::new(ffmpeg_sidecar::ffprobe::ffprobe_path())
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,avg_frame_rate,r_frame_rate",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            video_path_text,
        ])
        .output()?;
    if !probe_output.status.success() {
        return Err(MediaError::Probe {
            detail: format!(
                "ffprobe exited with {}: {}",
                probe_output.status,
                String::from_utf8_lossy(&probe_output.stderr).trim()
            ),
        });
    }
    parse_ffprobe_json(&probe_output.stdout)
}

fn parse_ffprobe_json(ffprobe_stdout: &[u8]) -> Result<VideoInfo, MediaError> {
    let parsed_output: FfprobeJsonOutput =
        serde_json::from_slice(ffprobe_stdout).map_err(|json_error| MediaError::Probe {
            detail: format!("ffprobe JSON did not parse: {json_error}"),
        })?;

    let video_stream = parsed_output
        .streams
        .first()
        .ok_or_else(|| MediaError::Probe {
            detail: "ffprobe reported no video stream".to_string(),
        })?;

    let duration_text = parsed_output
        .format
        .and_then(|format_section| format_section.duration)
        .ok_or_else(|| MediaError::Probe {
            detail: "ffprobe reported no container duration".to_string(),
        })?;
    let duration_sec: f64 = duration_text
        .parse()
        .map_err(|parse_error| MediaError::Probe {
            detail: format!("ffprobe duration {duration_text:?} did not parse: {parse_error}"),
        })?;

    let codec = video_stream
        .codec_name
        .clone()
        .ok_or_else(|| MediaError::Probe {
            detail: "ffprobe reported no codec_name".to_string(),
        })?;
    let width = video_stream.width.ok_or_else(|| MediaError::Probe {
        detail: "ffprobe reported no width".to_string(),
    })?;
    let height = video_stream.height.ok_or_else(|| MediaError::Probe {
        detail: "ffprobe reported no height".to_string(),
    })?;

    // avg_frame_rate can be "0/0" for some containers; fall back to
    // r_frame_rate before giving up.
    let fps = video_stream
        .avg_frame_rate
        .as_deref()
        .and_then(parse_frame_rate_fraction)
        .or_else(|| {
            video_stream
                .r_frame_rate
                .as_deref()
                .and_then(parse_frame_rate_fraction)
        })
        .ok_or_else(|| MediaError::Probe {
            detail: format!(
                "ffprobe reported no parseable frame rate (avg={:?}, r={:?})",
                video_stream.avg_frame_rate, video_stream.r_frame_rate
            ),
        })?;

    Ok(VideoInfo {
        duration_sec,
        codec,
        width,
        height,
        fps,
    })
}

/// Parse an ffprobe rational like `"30/1"` or `"30000/1001"` (or a bare
/// number like `"30"`) into frames per second. Returns `None` for zero,
/// negative, or malformed rates so callers can try a fallback field.
fn parse_frame_rate_fraction(rate_text: &str) -> Option<f64> {
    if let Some((numerator_text, denominator_text)) = rate_text.split_once('/') {
        let numerator: f64 = numerator_text.trim().parse().ok()?;
        let denominator: f64 = denominator_text.trim().parse().ok()?;
        if denominator.abs() < f64::EPSILON || numerator <= 0.0 {
            return None;
        }
        Some(numerator / denominator)
    } else {
        let rate: f64 = rate_text.trim().parse().ok()?;
        (rate > 0.0).then_some(rate)
    }
}

/// Fallback probe: run `ffmpeg -i <file> -frames:v 1 -f null -` and let the
/// sidecar parse duration/stream facts out of ffmpeg's own stderr banner.
/// `-frames:v 1` keeps the decode to a single frame; the header metadata we
/// need is logged before decoding starts.
fn probe_with_ffmpeg_stderr(video: &Path) -> Result<VideoInfo, MediaError> {
    let video_path_text = path_as_utf8(video, "probe")?;
    let mut child = FfmpegCommand::new()
        .input(video_path_text)
        .args(["-frames:v", "1", "-f", "null", "-"])
        .spawn()?;

    // Reap the child on EVERY path: an early return before `wait()` would
    // leak it as a zombie (`FfmpegChild` has no reaping `Drop`). The kill is
    // best-effort — on the error paths the child has usually exited already.
    let metadata_result = collect_stderr_metadata_and_drain(&mut child);
    if metadata_result.is_err() {
        let _ = child.kill();
    }
    let wait_result = child.wait();
    let metadata = metadata_result?;
    wait_result?;

    let duration_sec = metadata.duration().ok_or_else(|| MediaError::Probe {
        detail: "ffmpeg stderr reported no duration".to_string(),
    })?;
    let first_video_stream = metadata
        .input_streams
        .iter()
        .find(|stream| stream.is_video())
        .ok_or_else(|| MediaError::Probe {
            detail: "ffmpeg stderr reported no video stream".to_string(),
        })?;
    let video_stream_data = first_video_stream
        .video_data()
        .ok_or_else(|| MediaError::Probe {
            detail: "ffmpeg stderr video stream had no video data".to_string(),
        })?;

    Ok(VideoInfo {
        duration_sec,
        codec: first_video_stream.format.clone(),
        width: video_stream_data.width,
        height: video_stream_data.height,
        fps: f64::from(video_stream_data.fps),
    })
}

/// Parses ffmpeg's stderr banner into metadata, then drains the remaining
/// events so the child never blocks on the bounded event channel. Does NOT
/// wait on the child: the caller must kill/wait it on every path (dropping
/// the iterator early is safe — the sidecar's stderr thread keeps draining
/// after the channel closes).
fn collect_stderr_metadata_and_drain(
    child: &mut FfmpegChild,
) -> Result<FfmpegMetadata, MediaError> {
    let mut event_iterator = child.iter().map_err(|iterator_error| MediaError::Probe {
        detail: format!("failed to read ffmpeg events: {iterator_error}"),
    })?;
    let metadata = event_iterator
        .collect_metadata()
        .map_err(|metadata_error| MediaError::Probe {
            detail: format!("ffmpeg stderr metadata parse failed: {metadata_error}"),
        })?;
    for _remaining_event in event_iterator {}
    Ok(metadata)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Shape captured from a real ffprobe 7.0.2 run: duration and nb_frames
    // arrive as strings, while width and height arrive as numbers.
    const REAL_FFPROBE_JSON: &str = r#"{
        "format": { "duration": "10.000000" },
        "programs": [],
        "stream_groups": [],
        "streams": [
            {
                "avg_frame_rate": "30/1",
                "r_frame_rate": "30/1",
                "codec_name": "h264",
                "height": 480,
                "width": 640
            }
        ]
    }"#;

    #[test]
    fn parse_ffprobe_json_handles_real_output_shape() {
        let video_info = parse_ffprobe_json(REAL_FFPROBE_JSON.as_bytes()).expect("parses");
        assert_eq!(
            video_info,
            VideoInfo {
                duration_sec: 10.0,
                codec: "h264".to_string(),
                width: 640,
                height: 480,
                fps: 30.0,
            }
        );
    }

    #[test]
    fn parse_ffprobe_json_falls_back_to_r_frame_rate() {
        let json_with_broken_avg_rate = r#"{
            "format": { "duration": "4.0" },
            "streams": [
                {
                    "avg_frame_rate": "0/0",
                    "r_frame_rate": "30000/1001",
                    "codec_name": "av1",
                    "height": 240,
                    "width": 320
                }
            ]
        }"#;
        let video_info = parse_ffprobe_json(json_with_broken_avg_rate.as_bytes()).expect("parses");
        assert!((video_info.fps - 29.97).abs() < 0.01);
        assert_eq!(video_info.codec, "av1");
    }

    #[test]
    fn parse_ffprobe_json_rejects_missing_stream() {
        let json_without_streams = r#"{ "format": { "duration": "1.0" }, "streams": [] }"#;
        let probe_error = parse_ffprobe_json(json_without_streams.as_bytes());
        assert!(matches!(probe_error, Err(MediaError::Probe { .. })));
    }

    #[test]
    fn max_keyframe_gap_from_csv_finds_the_largest_interval() {
        // Dense keyframes every ~0.067s (I/P alternating at 30fps): small gap.
        let dense = "1,0.000000\n0,0.033333\n1,0.066667\n0,0.100000\n1,0.133333\n";
        assert!((max_keyframe_gap_from_csv(dense) - 0.066_667).abs() < 1e-4);
        // A long GOP: keyframes 2s apart.
        let sparse = "1,0.000000\n0,1.000000\n1,2.000000\n0,3.000000\n1,4.000000\n";
        assert!((max_keyframe_gap_from_csv(sparse) - 2.0).abs() < 1e-9);
        // N/A timestamps and non-keyframe rows are ignored.
        let messy = "1,N/A\n0,0.5\n1,0.000000\n1,0.500000\n";
        assert!((max_keyframe_gap_from_csv(messy) - 0.5).abs() < 1e-9);
        // Fewer than two keyframes => treat as sparse (infinite gap).
        assert!(max_keyframe_gap_from_csv("1,0.000000\n0,0.5\n").is_infinite());
        assert!(max_keyframe_gap_from_csv("").is_infinite());
    }

    #[test]
    fn parse_frame_rate_fraction_covers_common_forms() {
        let thirty = parse_frame_rate_fraction("30/1").expect("30/1 parses");
        assert!((thirty - 30.0).abs() < f64::EPSILON);
        let ntsc = parse_frame_rate_fraction("30000/1001").expect("ntsc parses");
        assert!((ntsc - 29.97).abs() < 0.01);
        let bare = parse_frame_rate_fraction("25").expect("bare number parses");
        assert!((bare - 25.0).abs() < f64::EPSILON);
        assert_eq!(parse_frame_rate_fraction("0/0"), None);
        assert_eq!(parse_frame_rate_fraction("garbage"), None);
        assert_eq!(parse_frame_rate_fraction("-30/1"), None);
    }
}
