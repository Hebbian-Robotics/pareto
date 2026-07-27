use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use ffmpeg_sidecar::command::FfmpegCommand;
use serde::{Deserialize, Serialize};

use crate::command_support::{
    ffmpeg_input_window, path_as_utf8, validate_time_span, wait_checking_log_errors,
};
use crate::error::MediaError;
use crate::preview_ladder::PreviewRungHeights;
use crate::probe::probe;
use crate::setup::ensure_ffmpeg;

/// Force a keyframe every this many seconds in preview/export clips, at the SAME
/// timestamps in every clip (the `force_key_frames` expression is identical
/// across cameras). Combined with constant frame rate and scene-cut keyframes
/// disabled, this gives strictly-uniform, aligned GOPs so a browser seek lands
/// on a nearby keyframe in EVERY camera at once — the synchronized multi-camera
/// viewer then seeks cleanly with minimal drift. 0.5s keeps seeks tight without
/// bloating these short clips too much (h264 default GOP is ~250 frames / ~8s,
/// which makes seeks snap to a distant keyframe and cameras land out of sync).
const KEYFRAME_INTERVAL_SEC: f64 = 0.5;

/// One source span to include in a concatenated output video.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConcatSegment {
    /// Source video file.
    pub file: PathBuf,
    /// Segment start within the source file, in seconds (inclusive).
    pub from_timestamp: f64,
    /// Segment end within the source file, in seconds (exclusive).
    pub to_timestamp: f64,
}

/// Extract `[start_sec, end_sec)` of `video` into `dest`, re-encoded as
/// h264/yuv420p at the given `crf` (never upscaling: the output height is capped
/// at the source via `scale=-2:'min(height,ih)'`, preset veryfast, `+faststart`,
/// audio stripped).
///
/// The clip is encoded constant-frame-rate with a keyframe every
/// [`KEYFRAME_INTERVAL_SEC`] at fixed timestamps (scene-cut keyframes disabled),
/// so seeks land on a nearby keyframe at the SAME time in every camera's clip
/// and the synchronized multi-camera viewer stays in lockstep with minimal
/// drift.
///
/// `height` is the REQUESTED rung and must be even (yuv420p chroma subsampling);
/// the `min(height,ih)` cap keeps a rung taller than the source at native size,
/// and `-2` keeps the width even even when the cap kicks in. `crf` is the h264
/// rate factor (lower = higher quality/larger); the caller owns the value
/// (previews use a lower crf than exports).
///
/// Re-encoding is mandatory for pareto: `LeRobot` sources are AV1, and
/// browser preview playback needs h264.
///
/// This function blocks the calling thread (spawns and waits on an ffmpeg
/// process). On an async runtime, wrap it in `tokio::task::spawn_blocking`.
///
/// # Errors
///
/// - [`MediaError::InvalidArguments`] for a bad time span, an odd or
///   too-small `height` (yuv420p requires even dimensions), or a non-UTF-8
///   path.
/// - [`MediaError::FfmpegUnavailable`] when ffmpeg cannot be set up.
/// - [`MediaError::CommandFailed`] when ffmpeg reports errors or exits
///   non-zero.
/// - [`MediaError::EmptyOutput`] when the destination file ends up empty.
/// - [`MediaError::Io`] for filesystem failures.
pub fn extract_clip_h264(
    video: &Path,
    start_sec: f64,
    end_sec: f64,
    height: u32,
    crf: u32,
    dest: &Path,
) -> Result<(), MediaError> {
    validate_time_span(start_sec, end_sec, "extract_clip_h264")?;
    if height < 2 || !height.is_multiple_of(2) {
        return Err(MediaError::InvalidArguments {
            detail: format!(
                "extract_clip_h264: height must be an even number >= 2 (yuv420p chroma \
                 subsampling), got {height}"
            ),
        });
    }
    ensure_ffmpeg()?;

    let video_path_text = path_as_utf8(video, "extract_clip_h264")?;
    let dest_path_text = path_as_utf8(dest, "extract_clip_h264")?;
    let span_sec = end_sec - start_sec;
    // Place a keyframe at 0, KEYFRAME_INTERVAL_SEC, 2*…, … — identical timestamps
    // in every clip, so seeks align across the camera grid (see the const).
    let force_key_frames_expr = format!("expr:gte(t,n_forced*{KEYFRAME_INTERVAL_SEC})");

    let mut child = ffmpeg_input_window(video_path_text, start_sec, span_sec)
        // -2 makes ffmpeg pick an even width matching the aspect ratio; the
        // `min(height,ih)` cap NEVER upscales (a rung taller than the source
        // stays native). The comma inside min() is escaped for the filtergraph.
        .filter(format!("scale=-2:'min({height}\\,ih)'"))
        .codec_video("libx264")
        .pix_fmt("yuv420p")
        .crf(crf)
        .preset("veryfast")
        // Constant frame rate + uniform, aligned keyframes so browser seeks land
        // cleanly and the synchronized cameras stay in lockstep. `-sc_threshold 0`
        // disables scene-cut keyframes so the forced cadence is the ONLY source
        // of keyframes (strictly uniform GOPs).
        .args(["-fps_mode", "cfr"])
        .args(["-sc_threshold", "0"])
        .args(["-force_key_frames", force_key_frames_expr.as_str()])
        .no_audio()
        // +faststart relocates the moov atom so browsers can start playback
        // before the download completes.
        .args(["-movflags", "+faststart"])
        .overwrite()
        .output(dest_path_text)
        .spawn()?;
    wait_checking_log_errors(&mut child, "extract_clip_h264")?;

    let dest_file_size = std::fs::metadata(dest)?.len();
    if dest_file_size == 0 {
        return Err(MediaError::EmptyOutput {
            context: format!("extract_clip_h264: {dest_path_text} is empty"),
        });
    }
    Ok(())
}

/// An NVIDIA NVDEC hardware decoder, selected by probing the input's codec so
/// the GPU preview pipeline decodes on-chip with the RIGHT decoder. The decoder
/// MUST match the input: `LeRobot` sources — and the stream-copied native
/// renditions derived from them — are AV1, while a downscale taken from an
/// already-h264 rung is h264. This is a closed set: anything NVDEC cannot decode
/// is rejected up front (there is no CPU fallback).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NvdecDecoder {
    Av1,
    H264,
    Hevc,
    Vp9,
}

impl NvdecDecoder {
    /// Maps an ffprobe `codec_name` to the matching NVDEC decoder, or `None`
    /// when NVDEC has no decoder for that codec (the GPU-only pipeline then
    /// fails cleanly instead of silently degrading to CPU).
    fn for_codec_name(codec_name: &str) -> Option<Self> {
        match codec_name {
            "av1" => Some(Self::Av1),
            "h264" => Some(Self::H264),
            "hevc" | "h265" => Some(Self::Hevc),
            "vp9" => Some(Self::Vp9),
            _ => None,
        }
    }

    /// The ffmpeg `-c:v` cuvid decoder name for this codec.
    fn ffmpeg_decoder_name(self) -> &'static str {
        match self {
            Self::Av1 => "av1_cuvid",
            Self::H264 => "h264_cuvid",
            Self::Hevc => "hevc_cuvid",
            Self::Vp9 => "vp9_cuvid",
        }
    }
}

/// Extract `[start_sec, end_sec)` of `video` once and encode EVERY rung of the
/// preview ladder from that single decode, entirely on the NVIDIA GPU: the
/// input's codec is probed and decoded ONCE on the hardware decoder
/// (`-hwaccel cuda -hwaccel_output_format cuda -c:v <codec>_cuvid`), the frames
/// STAY in CUDA memory, the rungs fan out with `split`, each is scaled on the
/// GPU with `scale_cuda`, and each is encoded with `h264_nvenc` — no host
/// download, no CPU codec. Every rung is written to `dest_dir/preview-{height}p.mp4`
/// and the `(height, path)` pairs are returned in the given order (h264/yuv420p,
/// CFR, aligned forced keyframes at [`KEYFRAME_INTERVAL_SEC`], scene cuts
/// disabled, `+faststart`, audio stripped, never upscaling).
///
/// This is GPU-ONLY by design: there is no CPU fallback, so preview generation
/// only runs on a GPU box whose ffmpeg carries the CUDA decoder/encoder. AV1
/// decode is the ingest/backfill bottleneck (NVDEC is ~an order of magnitude
/// faster than libdav1d) and h264 encode is offloaded too. The decoder is chosen
/// from the probed source codec, so this works whether the input is an AV1
/// source segment, the AV1 native rendition (a stream copy of that source), or
/// an already-h264 rung being downscaled further.
///
/// The ffmpeg build MUST match the NVIDIA driver's NVENC API: our serve image
/// pins an `FFmpeg` 8.0 build (nv-codec-headers sdk/13.0 → NVENC API 13.0, min
/// Linux driver 570), which works on the GPU VM's driver 580. A master/8.1
/// build (NVENC API 13.1, min driver 610.0) would fail encoder-open with
/// "Required: 13.1 Found: 13.0". The container must also expose the `video`
/// driver capability so `libnvidia-{decode,encode}.so` are mounted.
///
/// [`PreviewRungHeights`] carries the non-empty/deduplicated/even-and-`>= 2`
/// guarantees, so this function never re-checks them. The caller is still
/// responsible for having resolved the ladder against the source height
/// ([`PreviewRungHeights::resolve_for_source`]) — rungs are `<=` the source
/// height, so no upscale guard is needed here.
///
/// This function blocks the calling thread (spawns and waits on an ffmpeg
/// process). On an async runtime, wrap it in `tokio::task::spawn_blocking`.
///
/// # Errors
///
/// - [`MediaError::InvalidArguments`] for a bad time span, a non-UTF-8 path, or
///   a source codec NVDEC cannot decode.
/// - [`MediaError::FfmpegUnavailable`] when ffmpeg cannot be set up.
/// - [`MediaError::Probe`] when the source codec cannot be probed.
/// - [`MediaError::CommandFailed`] when ffmpeg lacks the CUDA decoder/encoder
///   or the GPU pipeline exits non-zero.
/// - [`MediaError::EmptyOutput`] when any rung file ends up empty.
/// - [`MediaError::Io`] for filesystem failures.
pub fn extract_preview_ladder(
    video: &Path,
    start_sec: f64,
    end_sec: f64,
    rung_heights: &PreviewRungHeights,
    crf: u32,
    dest_dir: &Path,
) -> Result<Vec<(u32, PathBuf)>, MediaError> {
    validate_time_span(start_sec, end_sec, "extract_preview_ladder")?;
    ensure_ffmpeg()?;
    let rung_heights = rung_heights.heights();

    let video_path_text = path_as_utf8(video, "extract_preview_ladder")?;
    // Detect what we are decoding so the right NVDEC decoder is selected: the
    // native rendition and raw source are AV1, but a downscale-from-an-h264-rung
    // is h264. A codec NVDEC cannot decode is rejected here (no CPU fallback).
    let source_codec = probe(video)?.codec;
    let nvdec_decoder = NvdecDecoder::for_codec_name(&source_codec).ok_or_else(|| {
        MediaError::InvalidArguments {
            detail: format!(
                "extract_preview_ladder: source codec {source_codec:?} has no NVDEC decoder; the \
                 GPU-only preview pipeline supports av1, h264, hevc, and vp9"
            ),
        }
    })?;
    let span_sec = end_sec - start_sec;

    // [0:v]split=N[s0]..[sN]; [sI]scale_cuda=..[vI]; ... — one NVDEC hardware
    // decode whose frames STAY in CUDA memory (`-hwaccel_output_format cuda`),
    // then N GPU `scale_cuda` branches fan out and feed `h264_nvenc` directly
    // (no host download). `w=-2` keeps width even; the rungs are already
    // <= the source height (resolve_preview_rungs upstream), so no min()/ih
    // upscale guard is needed here.
    let mut split_labels = String::new();
    for rung_ordinal in 0..rung_heights.len() {
        let _ = write!(split_labels, "[s{rung_ordinal}]");
    }
    let mut filtergraph = format!("[0:v]split={}{split_labels}", rung_heights.len());
    for (rung_ordinal, &height) in rung_heights.iter().enumerate() {
        let _ = write!(
            filtergraph,
            ";[s{rung_ordinal}]scale_cuda=w=-2:h={height}[v{rung_ordinal}]"
        );
    }

    // Input-side hwaccel + cuvid decoder selection MUST precede `-i`; the
    // shared `ffmpeg_input_window` helper cannot emit these, so build the
    // command directly (still input-side `-ss`/`-t`). The decoder is chosen from
    // the probed codec; `-hwaccel_output_format cuda` keeps the decoded frames
    // in CUDA memory so `scale_cuda` + `h264_nvenc` run entirely on the GPU.
    let mut command = FfmpegCommand::new();
    command
        .args(["-hwaccel", "cuda"])
        .args(["-hwaccel_output_format", "cuda"])
        .args(["-c:v", nvdec_decoder.ffmpeg_decoder_name()])
        .seek(format!("{start_sec}"))
        .duration(format!("{span_sec}"))
        .input(video_path_text);
    command.args(["-filter_complex", filtergraph.as_str()]);

    let rung_outputs = append_nvenc_rung_outputs(
        &mut command,
        rung_heights,
        crf,
        dest_dir,
        "extract_preview_ladder",
    )?;
    let mut child = command.spawn()?;
    wait_checking_log_errors(&mut child, "extract_preview_ladder")?;
    verify_rung_outputs(&rung_outputs, "extract_preview_ladder")?;
    Ok(rung_outputs)
}

/// Extract `[start_sec, end_sec)` of a DEPTH video and encode every rung of the
/// preview ladder as viridis-colorized h264, like [`extract_preview_ladder`]
/// does for RGB sources. Depth sources (e.g. HEVC `gray12le`) are decoded in
/// SOFTWARE — NVDEC has no monochrome high-bit-depth path and previews are
/// short clips, so CPU decode is fine — then colorized once and fanned out to
/// the rungs; each rung is still encoded with `h264_nvenc` (this runs on the
/// same GPU-worker ffmpeg build as the RGB ladder).
///
/// Colorization maps the decoded luma through ffmpeg's `pseudocolor` viridis
/// LUT. Depth videos store LOG-scaled values across the full sample range by
/// construction (`LeRobot` `video.use_log` encoding), so the direct LUT map IS
/// the perceptually right visualization — no per-frame normalization and no
/// metric inversion. The gray input is first widened to `yuv444p16le` because
/// `pseudocolor` writes color into chroma planes a gray format does not have
/// (fed gray, it would stay gray); any gray bit depth funnels through the same
/// 16-bit intermediate.
///
/// Same output contract as [`extract_preview_ladder`]: `dest_dir/preview-{height}p.mp4`
/// per rung, h264/yuv420p, CFR, aligned forced keyframes, `+faststart`, no
/// audio, never upscaling (rungs are pre-resolved against the source height).
///
/// This function blocks the calling thread (spawns and waits on an ffmpeg
/// process). On an async runtime, wrap it in `tokio::task::spawn_blocking`.
///
/// # Errors
///
/// Same failure surface as [`extract_preview_ladder`], minus the NVDEC codec
/// gate (the software decoder handles anything ffmpeg can decode).
pub fn extract_depth_preview_ladder(
    video: &Path,
    start_sec: f64,
    end_sec: f64,
    rung_heights: &PreviewRungHeights,
    crf: u32,
    dest_dir: &Path,
) -> Result<Vec<(u32, PathBuf)>, MediaError> {
    validate_time_span(start_sec, end_sec, "extract_depth_preview_ladder")?;
    ensure_ffmpeg()?;
    let rung_heights = rung_heights.heights();

    let video_path_text = path_as_utf8(video, "extract_depth_preview_ladder")?;
    let span_sec = end_sec - start_sec;

    let filtergraph = depth_preview_filtergraph(rung_heights);
    let mut command = FfmpegCommand::new();
    command
        .seek(format!("{start_sec}"))
        .duration(format!("{span_sec}"))
        .input(video_path_text);
    command.args(["-filter_complex", filtergraph.as_str()]);

    let rung_outputs = append_nvenc_rung_outputs(
        &mut command,
        rung_heights,
        crf,
        dest_dir,
        "extract_depth_preview_ladder",
    )?;
    let mut child = command.spawn()?;
    wait_checking_log_errors(&mut child, "extract_depth_preview_ladder")?;
    verify_rung_outputs(&rung_outputs, "extract_depth_preview_ladder")?;
    Ok(rung_outputs)
}

/// The depth colorize-and-fan-out filtergraph: widen the gray source to
/// 16-bit 4:4:4, viridis-map it ONCE, settle on yuv420p for h264, then split
/// to per-rung CPU `scale` branches labelled `[v{i}]` for the encoder maps.
fn depth_preview_filtergraph(rung_heights: &[u32]) -> String {
    let mut split_labels = String::new();
    for rung_ordinal in 0..rung_heights.len() {
        let _ = write!(split_labels, "[s{rung_ordinal}]");
    }
    let mut filtergraph = format!(
        "[0:v]format=yuv444p16le,pseudocolor=preset=viridis,format=yuv420p,split={}{split_labels}",
        rung_heights.len()
    );
    for (rung_ordinal, &height) in rung_heights.iter().enumerate() {
        let _ = write!(
            filtergraph,
            ";[s{rung_ordinal}]scale=w=-2:h={height}[v{rung_ordinal}]"
        );
    }
    filtergraph
}

/// Append one `h264_nvenc` output per rung to `command`, mapped from the
/// filtergraph's `[v{i}]` labels, returning `(height, dest_path)` pairs in
/// rung order. Encoder settings are the preview output contract shared by the
/// RGB and depth ladders: constant quality (`-rc vbr -cq {crf} -b:v 0`,
/// nvenc's CRF analogue), CFR, scene-cut splitting disabled (`-no-scenecut 1`,
/// the nvenc equivalent of libx264 `-sc_threshold 0`), and `-forced-idr 1` so
/// the forced 0.5s keyframes are true IDR frames for clean multi-camera
/// seeking.
fn append_nvenc_rung_outputs(
    command: &mut FfmpegCommand,
    rung_heights: &[u32],
    crf: u32,
    dest_dir: &Path,
    context: &str,
) -> Result<Vec<(u32, PathBuf)>, MediaError> {
    let crf_text = crf.to_string();
    let force_key_frames_expr = format!("expr:gte(t,n_forced*{KEYFRAME_INTERVAL_SEC})");
    let mut rung_outputs = Vec::with_capacity(rung_heights.len());
    for (rung_ordinal, &height) in rung_heights.iter().enumerate() {
        let dest_path = dest_dir.join(format!("preview-{height}p.mp4"));
        let dest_path_text = path_as_utf8(&dest_path, context)?.to_owned();
        command
            .args(["-map", &format!("[v{rung_ordinal}]")])
            .codec_video("h264_nvenc")
            .args(["-preset", "p4"])
            .args(["-rc", "vbr"])
            .args(["-cq", crf_text.as_str()])
            .args(["-b:v", "0"])
            .args(["-fps_mode", "cfr"])
            .args(["-no-scenecut", "1"])
            .args(["-forced-idr", "1"])
            .args(["-force_key_frames", force_key_frames_expr.as_str()])
            .no_audio()
            .args(["-movflags", "+faststart"])
            .overwrite()
            .output(dest_path_text);
        rung_outputs.push((height, dest_path));
    }
    Ok(rung_outputs)
}

fn verify_rung_outputs(rung_outputs: &[(u32, PathBuf)], context: &str) -> Result<(), MediaError> {
    for (height, dest_path) in rung_outputs {
        let dest_file_size = std::fs::metadata(dest_path)?.len();
        if dest_file_size == 0 {
            return Err(MediaError::EmptyOutput {
                context: format!("{context}: {height}p rung {} is empty", dest_path.display()),
            });
        }
    }
    Ok(())
}

/// Stream-COPY `[start_sec, end_sec)` of `video` into `dest` WITHOUT
/// re-encoding (`-c copy`): the source packets are cut and remuxed, so the
/// preview keeps the SOURCE codec and is bit-for-bit source quality (no
/// generational re-encode loss) at a fraction of the CPU of
/// [`extract_clip_h264`].
///
/// CORRECTNESS: `-ss` before `-i` with `-c copy` starts the output at the
/// keyframe at or before `start_sec`, so the copy is only frame-accurate when
/// the source's keyframes are DENSE. Callers must gate this on
/// [`crate::probe_max_keyframe_interval_sec`] (or equivalent knowledge that the
/// source is near-all-intra, as `LeRobot` AV1 is) — on a long-GOP source the
/// copy would begin up to a full GOP early. Output timestamps are reset toward
/// zero (`-avoid_negative_ts make_zero`) and the moov atom is relocated
/// (`+faststart`) so browsers can start playback before the download finishes;
/// audio is dropped for parity with [`extract_clip_h264`].
///
/// This function blocks the calling thread (spawns and waits on an ffmpeg
/// process). On an async runtime, wrap it in `tokio::task::spawn_blocking`.
///
/// # Errors
///
/// - [`MediaError::InvalidArguments`] for a bad time span or a non-UTF-8 path.
/// - [`MediaError::FfmpegUnavailable`] when ffmpeg cannot be set up.
/// - [`MediaError::CommandFailed`] when ffmpeg reports errors or exits
///   non-zero.
/// - [`MediaError::EmptyOutput`] when the destination file ends up empty.
/// - [`MediaError::Io`] for filesystem failures.
pub fn copy_clip_range(
    video: &Path,
    start_sec: f64,
    end_sec: f64,
    dest: &Path,
) -> Result<(), MediaError> {
    validate_time_span(start_sec, end_sec, "copy_clip_range")?;
    ensure_ffmpeg()?;

    let video_path_text = path_as_utf8(video, "copy_clip_range")?;
    let dest_path_text = path_as_utf8(dest, "copy_clip_range")?;
    let span_sec = end_sec - start_sec;

    let mut child = ffmpeg_input_window(video_path_text, start_sec, span_sec)
        .args(["-c", "copy"])
        .no_audio()
        // Rebase timestamps so the preview starts at t=0 like the encoded rungs.
        .args(["-avoid_negative_ts", "make_zero"])
        .args(["-movflags", "+faststart"])
        .overwrite()
        .output(dest_path_text)
        .spawn()?;
    wait_checking_log_errors(&mut child, "copy_clip_range")?;

    let dest_file_size = std::fs::metadata(dest)?.len();
    if dest_file_size == 0 {
        return Err(MediaError::EmptyOutput {
            context: format!("copy_clip_range: {dest_path_text} is empty"),
        });
    }
    Ok(())
}

/// Re-encode each segment to h264 (consistent parameters, via
/// [`extract_clip_h264`]) and join them losslessly with the concat demuxer
/// (`-f concat -safe 0`, stream copy) into `dest`.
///
/// Returns each segment's `[from, to)` range within the OUTPUT file, computed
/// from the actual durations of the re-encoded parts (probed, since encoders
/// snap spans to frame boundaries). Ranges are contiguous starting at 0.
///
/// All segments must share the same aspect ratio for stream-copy concat to
/// produce a sane file; pareto always concatenates clips from the same
/// camera, which guarantees this.
///
/// This function blocks the calling thread (spawns and waits on several
/// ffmpeg processes). On an async runtime, wrap it in
/// `tokio::task::spawn_blocking`.
///
/// # Errors
///
/// - [`MediaError::InvalidArguments`] for an empty segment list or arguments
///   rejected by [`extract_clip_h264`].
/// - [`MediaError::FfmpegUnavailable`] when ffmpeg cannot be set up.
/// - [`MediaError::CommandFailed`] when any ffmpeg invocation fails.
/// - [`MediaError::Probe`] when a re-encoded part or the final file cannot be
///   probed.
/// - [`MediaError::EmptyOutput`] when the final file has no duration.
/// - [`MediaError::Io`] for filesystem failures.
pub fn concat_segments_h264(
    segments: &[ConcatSegment],
    height: u32,
    crf: u32,
    dest: &Path,
) -> Result<Vec<(f64, f64)>, MediaError> {
    if segments.is_empty() {
        return Err(MediaError::InvalidArguments {
            detail: "concat_segments_h264: segment list is empty".to_string(),
        });
    }
    ensure_ffmpeg()?;

    // Keep the real encoder scratch files beside the destination. Export
    // workers observe that staging tree and refresh liveness only when bytes
    // genuinely advance; the system temp directory would make a single long
    // segment invisible to the watchdog. A sibling also guarantees the same
    // filesystem and is removed automatically on every return path.
    let destination_parent = dest
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty());
    let concat_work_dir = tempfile::Builder::new()
        .prefix(".pareto-concat-")
        .tempdir_in(destination_parent.unwrap_or_else(|| Path::new(".")))?;
    let mut part_file_paths = Vec::with_capacity(segments.len());
    for (segment_ordinal, segment) in segments.iter().enumerate() {
        let part_file_path = concat_work_dir
            .path()
            .join(format!("part_{segment_ordinal:04}.mp4"));
        extract_clip_h264(
            &segment.file,
            segment.from_timestamp,
            segment.to_timestamp,
            height,
            crf,
            &part_file_path,
        )?;
        part_file_paths.push(part_file_path);
    }

    // Probe the actual part durations: the encoder snaps each span to frame
    // boundaries, so requested spans and produced durations differ slightly.
    let mut output_ranges = Vec::with_capacity(part_file_paths.len());
    let mut output_cursor_sec = 0.0_f64;
    let mut concat_list_text = String::new();
    for part_file_path in &part_file_paths {
        let part_info = probe(part_file_path)?;
        output_ranges.push((
            output_cursor_sec,
            output_cursor_sec + part_info.duration_sec,
        ));
        output_cursor_sec += part_info.duration_sec;
        concat_list_text.push_str(&concat_list_line(part_file_path)?);
    }
    let concat_list_path = concat_work_dir.path().join("concat_list.txt");
    std::fs::write(&concat_list_path, concat_list_text)?;

    let mut child = FfmpegCommand::new()
        .format("concat")
        // -safe 0 permits absolute paths in the list file.
        .args(["-safe", "0"])
        .input(path_as_utf8(&concat_list_path, "concat_segments_h264")?)
        // Parts were just encoded with identical parameters, so stream copy
        // is lossless and fast.
        .args(["-c", "copy", "-movflags", "+faststart"])
        .overwrite()
        .output(path_as_utf8(dest, "concat_segments_h264")?)
        .spawn()?;
    wait_checking_log_errors(&mut child, "concat_segments_h264")?;

    let final_info = probe(dest)?;
    if final_info.duration_sec <= 0.0 {
        return Err(MediaError::EmptyOutput {
            context: format!(
                "concat_segments_h264: {} probed with zero duration",
                dest.display()
            ),
        });
    }
    let expected_total_sec = output_cursor_sec;
    if (final_info.duration_sec - expected_total_sec).abs() > 0.5 {
        tracing::warn!(
            probed_duration_sec = final_info.duration_sec,
            expected_total_sec,
            dest = %dest.display(),
            "concatenated file duration drifted from the sum of its parts"
        );
    }
    Ok(output_ranges)
}

/// One `file` directive for the concat demuxer list. ffmpeg's list syntax
/// wraps paths in single quotes; embedded single quotes must be escaped as
/// `'\''` (close quote, escaped quote, reopen quote).
fn concat_list_line(part_file_path: &Path) -> Result<String, MediaError> {
    let path_text = path_as_utf8(part_file_path, "concat_segments_h264 list")?;
    let escaped_path = path_text.replace('\'', "'\\''");
    Ok(format!("file '{escaped_path}'\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_filtergraph_colorizes_once_and_fans_out_per_rung() {
        assert_eq!(
            depth_preview_filtergraph(&[480, 240]),
            "[0:v]format=yuv444p16le,pseudocolor=preset=viridis,format=yuv420p,\
             split=2[s0][s1];[s0]scale=w=-2:h=480[v0];[s1]scale=w=-2:h=240[v1]"
        );
    }

    #[test]
    fn concat_list_line_quotes_plain_paths() {
        let line = concat_list_line(Path::new("/tmp/part_0000.mp4")).expect("plain path");
        assert_eq!(line, "file '/tmp/part_0000.mp4'\n");
    }

    #[test]
    fn concat_list_line_escapes_embedded_single_quotes() {
        let line = concat_list_line(Path::new("/tmp/it's here/part.mp4")).expect("quoted path");
        assert_eq!(line, "file '/tmp/it'\\''s here/part.mp4'\n");
    }

    #[test]
    fn extract_clip_h264_rejects_odd_or_tiny_heights() {
        let video = Path::new("/nonexistent/video.mp4");
        let dest = Path::new("/nonexistent/out.mp4");
        assert!(matches!(
            extract_clip_h264(video, 0.0, 1.0, 241, 20, dest),
            Err(MediaError::InvalidArguments { .. })
        ));
        assert!(matches!(
            extract_clip_h264(video, 0.0, 1.0, 0, 20, dest),
            Err(MediaError::InvalidArguments { .. })
        ));
    }

    #[test]
    fn copy_clip_range_rejects_bad_time_spans_before_touching_ffmpeg() {
        let video = Path::new("/nonexistent/video.mp4");
        let dest = Path::new("/nonexistent/out.mp4");
        assert!(matches!(
            copy_clip_range(video, 5.0, 5.0, dest),
            Err(MediaError::InvalidArguments { .. })
        ));
        assert!(matches!(
            copy_clip_range(video, 6.0, 5.0, dest),
            Err(MediaError::InvalidArguments { .. })
        ));
    }

    #[test]
    fn concat_segments_h264_rejects_empty_segment_list() {
        assert!(matches!(
            concat_segments_h264(&[], 240, 28, Path::new("/nonexistent/out.mp4")),
            Err(MediaError::InvalidArguments { .. })
        ));
    }

    #[test]
    fn nvdec_decoder_maps_supported_codecs_and_rejects_the_rest() {
        assert_eq!(NvdecDecoder::for_codec_name("av1"), Some(NvdecDecoder::Av1));
        assert_eq!(
            NvdecDecoder::for_codec_name("h264"),
            Some(NvdecDecoder::H264)
        );
        assert_eq!(
            NvdecDecoder::for_codec_name("hevc"),
            Some(NvdecDecoder::Hevc)
        );
        assert_eq!(
            NvdecDecoder::for_codec_name("h265"),
            Some(NvdecDecoder::Hevc)
        );
        assert_eq!(NvdecDecoder::for_codec_name("vp9"), Some(NvdecDecoder::Vp9));
        assert_eq!(NvdecDecoder::Av1.ffmpeg_decoder_name(), "av1_cuvid");
        assert_eq!(NvdecDecoder::H264.ffmpeg_decoder_name(), "h264_cuvid");
        assert_eq!(NvdecDecoder::Hevc.ffmpeg_decoder_name(), "hevc_cuvid");
        assert_eq!(NvdecDecoder::Vp9.ffmpeg_decoder_name(), "vp9_cuvid");
        assert_eq!(NvdecDecoder::for_codec_name("prores"), None);
        assert_eq!(NvdecDecoder::for_codec_name(""), None);
    }

    #[test]
    fn extract_preview_ladder_rejects_a_bad_time_span_before_touching_ffmpeg() {
        // The rung list can no longer be wrong — `PreviewRungHeights` has no
        // empty or odd-height inhabitant — so the time span is the only
        // argument left to reject, and it is rejected before any
        // ffmpeg/ffprobe process runs (this holds on a non-GPU devbox).
        assert!(matches!(
            extract_preview_ladder(
                Path::new("/nonexistent/video.mp4"),
                1.0,
                0.0,
                &PreviewRungHeights::parse([480]).expect("valid rungs"),
                20,
                Path::new("/nonexistent"),
            ),
            Err(MediaError::InvalidArguments { .. })
        ));
    }
}
