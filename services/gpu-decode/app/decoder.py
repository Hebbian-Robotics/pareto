"""Persistent per-GPU NVDEC workers and frame sampling business logic."""

from __future__ import annotations

import importlib
import logging
import math
import queue
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from app.config import DecoderServiceConfig

UnsignedByteArray = NDArray[np.uint8]
# COORDINATE: crates/index-core/src/clip_sampling_contract.rs and app/schemas.py
# enforce the same wire-contract limit.
MAX_REGULAR_FRAMES_PER_CLIP = 4_096
NATIVE_DECODE_BATCH_FRAME_LIMIT = 512
# PyNvVideoCodec's get_batch_frames_by_index raises `IndexError: list index out
# of range` for a STRIDED (non-contiguous) batch that reaches the final GOP of a
# video; CONTIGUOUS batches are always safe. We therefore decode
# contiguous [lo, hi] windows and keep only the requested frames. Requested
# indices within this gap coalesce into one window so densely-sampled clips
# collapse many seeks into a single forward decode, while sparsely-sampled clips
# (the default n=0.5 stride is ~one frame per dataset-second) stay at ~zero
# wasted decodes. A seek already decodes from the preceding keyframe, so
# coalescing a small gap is nearly free.
CONTIGUOUS_DECODE_MAX_GAP = 8
WORKER_QUEUE_POLL_INTERVAL_SECONDS = 0.1

logger = logging.getLogger(__name__)


class InvalidDecodeRequest(ValueError):
    """A caller-supplied clip request violates the decode contract."""


class VideoDecodeFailure(RuntimeError):
    """NVDEC, color conversion, resize, or JPEG encoding failed."""


class DecoderPoolUnavailable(RuntimeError):
    """The persistent worker pool is not accepting work."""


class DecoderQueueFull(RuntimeError):
    """Every per-GPU queue is at capacity."""


@dataclass(frozen=True)
class ClipSamplingPlan:
    regular_source_timestamps: tuple[float, ...]
    regular_selection_timestamps: tuple[float, ...]
    last_episode_timestamp: float


@dataclass(frozen=True)
class DecodeClipCommand:
    video_path: str
    start_sec: float
    end_sec: float
    max_dim: int
    sampling_plan: ClipSamplingPlan


@dataclass(frozen=True)
class EncodedFrame:
    t_sec: float
    jpeg: bytes


@dataclass(frozen=True)
class DecodedClip:
    frames: list[EncodedFrame]
    last_frame: EncodedFrame


@dataclass(frozen=True)
class SelectedClipFrames:
    """Source indices and response labels shared by every decode backend."""

    regular_timestamps: tuple[float, ...]
    regular_frame_indices: tuple[int, ...]
    unique_frame_indices: tuple[int, ...]
    final_frame_index: int
    last_frame_label: float


class FrameSelectionSession(Protocol):
    """Metadata and timestamp mapping required by the sampling contract."""

    @property
    def frame_count(self) -> int: ...

    @property
    def duration_sec(self) -> float: ...

    def prepare_video(self, video_path: str) -> None: ...

    def frame_index_from_time(self, time_sec: float) -> int: ...

    def close(self) -> None: ...


class VideoDecoderSession(FrameSelectionSession, Protocol):
    """One worker-thread-owned host-frame decoder session pinned to one GPU."""

    def decode_frames_by_index(self, frame_indices: Sequence[int]) -> list[UnsignedByteArray]: ...


DecoderSessionFactory = Callable[[int], VideoDecoderSession]


def validate_decode_clip_command(command: DecodeClipCommand) -> None:
    numeric_values = {
        "start_sec": command.start_sec,
        "end_sec": command.end_sec,
        "last_episode_timestamp": command.sampling_plan.last_episode_timestamp,
    }
    numeric_values.update(
        {
            f"regular_source_timestamps[{frame_ordinal}]": timestamp
            for frame_ordinal, timestamp in enumerate(
                command.sampling_plan.regular_source_timestamps
            )
        }
    )
    numeric_values.update(
        {
            f"regular_selection_timestamps[{frame_ordinal}]": timestamp
            for frame_ordinal, timestamp in enumerate(
                command.sampling_plan.regular_selection_timestamps
            )
        }
    )
    for field_name, field_value in numeric_values.items():
        if not math.isfinite(field_value):
            raise InvalidDecodeRequest(f"{field_name} must be finite")
    if not command.video_path.strip():
        raise InvalidDecodeRequest("video_path must not be empty")
    if command.start_sec < 0:
        raise InvalidDecodeRequest("start_sec must be non-negative")
    if command.end_sec <= command.start_sec:
        raise InvalidDecodeRequest("end_sec must be greater than start_sec")
    if command.max_dim < 2:
        raise InvalidDecodeRequest("max_dim must be at least 2")
    # Zero regular frames is a valid plan: a clip shorter than one sample
    # interval is represented by its endpoint frame alone (CPU-path parity).
    regular_frame_count = len(command.sampling_plan.regular_source_timestamps)
    if regular_frame_count != len(command.sampling_plan.regular_selection_timestamps):
        raise InvalidDecodeRequest("sampling plan source and selection timestamp counts must match")
    if regular_frame_count > MAX_REGULAR_FRAMES_PER_CLIP:
        raise InvalidDecodeRequest(
            f"sampling plan contains {regular_frame_count} regular frames; "
            f"maximum is {MAX_REGULAR_FRAMES_PER_CLIP}"
        )
    if any(
        timestamp < command.start_sec or timestamp >= command.end_sec
        for timestamp in command.sampling_plan.regular_source_timestamps
    ):
        raise InvalidDecodeRequest(
            "sampling plan source timestamps must be inside the half-open clip interval"
        )
    if any(
        timestamp < command.start_sec or timestamp > command.end_sec
        for timestamp in command.sampling_plan.regular_selection_timestamps
    ):
        raise InvalidDecodeRequest(
            "sampling plan selection timestamps must be inside the closed clip interval"
        )
    clip_duration_sec = command.end_sec - command.start_sec
    if not 0.0 <= command.sampling_plan.last_episode_timestamp < clip_duration_sec:
        raise InvalidDecodeRequest(
            "sampling plan last episode timestamp must be inside the clip duration"
        )
    try:
        video_is_file = Path(command.video_path).is_file()
    except OSError as path_error:
        raise InvalidDecodeRequest(
            f"video_path could not be inspected: {path_error}"
        ) from path_error
    if not video_is_file:
        raise InvalidDecodeRequest(f"video_path is not a readable file: {command.video_path}")


def plan_contiguous_decode_windows(
    frame_indices: Sequence[int],
) -> tuple[tuple[int, int], ...]:
    """Group requested indices into contiguous ``(lo, hi)`` decode windows.

    Each window is a gap-free ``[lo, hi]`` range decoded by one
    ``get_batch_frames_by_index`` call, which sidesteps the strided-batch EOF
    bug (see [`CONTIGUOUS_DECODE_MAX_GAP`]). Consecutive requested indices merge
    into one window while the gap between them stays within
    ``CONTIGUOUS_DECODE_MAX_GAP`` and the window stays within
    ``NATIVE_DECODE_BATCH_FRAME_LIMIT`` frames.
    """
    unique_sorted_indices = sorted(set(frame_indices))
    if not unique_sorted_indices:
        return ()
    windows: list[tuple[int, int]] = []
    window_lo = window_hi = unique_sorted_indices[0]
    for frame_index in unique_sorted_indices[1:]:
        extends_current_window = (
            frame_index - window_hi <= CONTIGUOUS_DECODE_MAX_GAP
            and frame_index - window_lo < NATIVE_DECODE_BATCH_FRAME_LIMIT
        )
        if extends_current_window:
            window_hi = frame_index
        else:
            windows.append((window_lo, window_hi))
            window_lo = window_hi = frame_index
    windows.append((window_lo, window_hi))
    return tuple(windows)


def calculate_resized_dimensions(width: int, height: int, max_dim: int) -> tuple[int, int]:
    """Fit within max_dim, never upscale, and force both dimensions divisible by two."""
    if width < 2 or height < 2:
        raise VideoDecodeFailure(
            f"decoded frame is too small to encode as 4:2:0 JPEG: {width}x{height}"
        )
    bounding_width = min(width, max_dim)
    bounding_height = min(height, max_dim)
    # This is FFmpeg's integer av_rescale(..., AV_ROUND_NEAR_INF) calculation
    # followed by force_original_aspect_ratio=decrease and force_divisible_by=2.
    aspect_scaled_width = ((bounding_height * width + height) // (height * 2)) * 2
    aspect_scaled_height = ((bounding_width * height + width) // (width * 2)) * 2
    resized_width = min(aspect_scaled_width, bounding_width) // 2 * 2
    resized_height = min(aspect_scaled_height, bounding_height) // 2 * 2
    return resized_width, resized_height


def encode_nv12_frame_as_jpeg(
    nv12_frame: UnsignedByteArray, *, max_dim: int, jpeg_quality: int
) -> bytes:
    """Convert one host NV12 frame to a resized JPEG."""
    if nv12_frame.dtype != np.uint8 or nv12_frame.ndim != 2:
        raise VideoDecodeFailure(
            f"expected a two-dimensional uint8 NV12 frame, got {nv12_frame.shape} {nv12_frame.dtype}"
        )
    nv12_height, width = nv12_frame.shape
    if nv12_height % 3 != 0:
        raise VideoDecodeFailure(f"invalid NV12 buffer height: {nv12_height}")
    height = nv12_height * 2 // 3
    try:
        bgr_frame = cv2.cvtColor(nv12_frame, cv2.COLOR_YUV2BGR_NV12)
    except cv2.error as conversion_error:
        raise VideoDecodeFailure(
            f"NV12 to BGR conversion failed: {conversion_error}"
        ) from conversion_error

    resized_width, resized_height = calculate_resized_dimensions(width, height, max_dim)
    if (resized_width, resized_height) != (width, height):
        try:
            bgr_frame = cv2.resize(
                bgr_frame,
                (resized_width, resized_height),
                interpolation=cv2.INTER_AREA,
            )
        except cv2.error as resize_error:
            raise VideoDecodeFailure(f"frame resize failed: {resize_error}") from resize_error
    try:
        encoding_succeeded, encoded_jpeg = cv2.imencode(
            ".jpg",
            bgr_frame,
            [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
        )
    except cv2.error as encoding_error:
        raise VideoDecodeFailure(f"JPEG encoding failed: {encoding_error}") from encoding_error
    if not encoding_succeeded:
        raise VideoDecodeFailure("OpenCV failed to encode a JPEG")
    return encoded_jpeg.tobytes()


def materialize_borrowed_frames(
    borrowed_frames: Sequence[object], synchronize_device: Callable[[], None]
) -> list[UnsignedByteArray]:
    """Copy borrowed decoder buffers into owned host arrays.

    NVDEC fills the buffers it returns through asynchronous device-to-host
    copies and recycles them from an internal pool on later native calls.
    Reading one before the device quiesces (or after the pool recycles it)
    yields uninitialized NV12 — the purple/green first-frame corruption that
    reached production thumbnails and embeddings on cold sessions. The device
    must quiesce first, and every frame must be copied out of the pool before
    the next native call.
    """
    synchronize_device()
    return [
        cast(UnsignedByteArray, np.from_dlpack(cast(Any, borrowed_frame)).copy())
        for borrowed_frame in borrowed_frames
    ]


class NvCodecDecoderSession:
    """A persistent host-NV12 decoder owned by exactly one worker thread."""

    def __init__(self, gpu_id: int, decoder_cache_size: int) -> None:
        try:
            nvcodec_module: Any = importlib.import_module("PyNvVideoCodec")
            # torch is the only CUDA runtime binding available in the sidecar
            # image (installed via the `transcode` extra); the sampling path
            # needs it to quiesce NVDEC's asynchronous copies before reading
            # returned frame buffers. Failing here surfaces at pool startup.
            torch_module: Any = importlib.import_module("torch")
        except Exception as import_error:
            raise VideoDecodeFailure(
                f"could not load decoder runtime modules: {import_error}"
            ) from import_error
        self._gpu_id = gpu_id
        self._decoder_cache_size = decoder_cache_size
        self._torch_cuda = torch_module.cuda
        self._simple_decoder_class = nvcodec_module.SimpleDecoder
        self._output_color_type = nvcodec_module.OutputColorType.NATIVE
        self._decoder: Any | None = None
        self._current_video_path: str | None = None
        self._frame_count: int | None = None
        self._duration_sec: float | None = None

    @property
    def frame_count(self) -> int:
        if self._frame_count is None:
            raise VideoDecodeFailure("decoder session has no prepared video metadata")
        return self._frame_count

    @property
    def duration_sec(self) -> float:
        if self._duration_sec is None:
            raise VideoDecodeFailure("decoder session has no prepared video metadata")
        return self._duration_sec

    def prepare_video(self, video_path: str) -> None:
        if self._current_video_path == video_path and self._decoder is not None:
            return
        try:
            if self._decoder is None:
                self._decoder = self._simple_decoder_class(
                    video_path,
                    gpu_id=self._gpu_id,
                    use_device_memory=False,
                    decoder_cache_size=self._decoder_cache_size,
                    output_color_type=self._output_color_type,
                )
            else:
                self._decoder.reconfigure_decoder(video_path)
            stream_metadata = self._decoder.get_stream_metadata()
            frame_count = int(stream_metadata.num_frames)
            duration_sec = float(stream_metadata.duration)
            if frame_count <= 0:
                raise VideoDecodeFailure(
                    f"GPU {self._gpu_id} reported an invalid frame count for {video_path}: "
                    f"{frame_count}"
                )
            if not math.isfinite(duration_sec) or duration_sec <= 0:
                raise VideoDecodeFailure(
                    f"GPU {self._gpu_id} reported an invalid duration for {video_path}: "
                    f"{duration_sec}"
                )
        except Exception as decoder_error:
            self._decoder = None
            self._current_video_path = None
            self._frame_count = None
            self._duration_sec = None
            raise VideoDecodeFailure(
                f"GPU {self._gpu_id} could not open {video_path}: {decoder_error}"
            ) from decoder_error
        self._current_video_path = video_path
        self._frame_count = frame_count
        self._duration_sec = duration_sec

    def frame_index_from_time(self, time_sec: float) -> int:
        if self._decoder is None:
            raise VideoDecodeFailure("decoder session has no prepared video")
        try:
            return int(self._decoder.get_index_from_time_in_seconds(time_sec))
        except Exception as index_error:
            raise VideoDecodeFailure(
                f"GPU {self._gpu_id} could not map timestamp {time_sec}: {index_error}"
            ) from index_error

    def decode_frames_by_index(self, frame_indices: Sequence[int]) -> list[UnsignedByteArray]:
        if self._decoder is None:
            raise VideoDecodeFailure("decoder session has no prepared video")
        if not frame_indices:
            return []
        requested_frame_indices = set(frame_indices)
        decoded_frame_by_index: dict[int, UnsignedByteArray] = {}
        try:
            for window_lo, window_hi in plan_contiguous_decode_windows(frame_indices):
                contiguous_window = list(range(window_lo, window_hi + 1))
                # Reset the cursor so each contiguous native call is independent;
                # PyNvVideoCodec 2.1.0 otherwise returns frames shifted by one
                # after a prior indexed batch on the same persistent decoder.
                self._decoder.seek_to_index(window_lo)
                window_frames = self._decoder.get_batch_frames_by_index(contiguous_window)
                if len(window_frames) != len(contiguous_window):
                    raise VideoDecodeFailure(
                        f"GPU {self._gpu_id} returned {len(window_frames)} frames for the "
                        f"contiguous window {window_lo}..{window_hi} "
                        f"({len(contiguous_window)} frames)"
                    )
                requested_window_frames = [
                    (window_frame_index, decoded_frame)
                    for window_frame_index, decoded_frame in zip(
                        contiguous_window, window_frames, strict=True
                    )
                    if window_frame_index in requested_frame_indices
                ]
                owned_frames = materialize_borrowed_frames(
                    [decoded_frame for _, decoded_frame in requested_window_frames],
                    self._synchronize_device,
                )
                for (window_frame_index, _), owned_frame in zip(
                    requested_window_frames, owned_frames, strict=True
                ):
                    decoded_frame_by_index[window_frame_index] = owned_frame
        except VideoDecodeFailure:
            raise
        except Exception as decode_error:
            raise VideoDecodeFailure(
                f"GPU {self._gpu_id} failed to decode frame indices: {decode_error}"
            ) from decode_error
        # Return in the caller's requested order; callers zip against the same
        # index sequence to label frames.
        return [decoded_frame_by_index[frame_index] for frame_index in frame_indices]

    def _synchronize_device(self) -> None:
        self._torch_cuda.synchronize(self._gpu_id)

    def close(self) -> None:
        # PyNvVideoCodec 2.1.0 exposes SimpleDecoder.stop() in Python but its
        # extension object does not implement it. Releasing the persistent
        # wrapper is the supported cleanup path in this version.
        self._decoder = None
        self._current_video_path = None
        self._frame_count = None
        self._duration_sec = None


def frame_index_from_time_with_eof_clamp(
    decoder_session: FrameSelectionSession, time_sec: float
) -> int:
    """Map an in-range time normally, or return the exclusive index at EOF.

    The EOF comparison must model PyNvVideoCodec's TsFromTime, which compares
    in float32: a float64 timestamp a hair below the duration can round UP
    past it (one float32 ulp at t≈2400s is ~1.4e-4s) and raise error 801 for
    the last episode packed in a multi-episode video file.
    """
    if time_sec >= decoder_session.duration_sec:
        return decoder_session.frame_count
    if np.float32(time_sec) >= np.float32(decoder_session.duration_sec):
        return decoder_session.frame_count
    try:
        return decoder_session.frame_index_from_time(time_sec)
    except VideoDecodeFailure:
        # The native decoder's internal duration can sit below the container
        # metadata duration (demuxer drift). A mapping failure inside the last
        # frame of the file is the same EOF ambiguity, not a decode error.
        last_frame_duration = decoder_session.duration_sec / decoder_session.frame_count
        if time_sec >= decoder_session.duration_sec - last_frame_duration:
            return decoder_session.frame_count
        raise


def select_clip_frames(
    command: DecodeClipCommand, decoder_session: FrameSelectionSession
) -> SelectedClipFrames:
    """Resolve the exact source indices and labels used by CPU and GPU paths."""
    decoder_session.prepare_video(command.video_path)
    sampling_plan = command.sampling_plan

    first_frame_index = frame_index_from_time_with_eof_clamp(decoder_session, command.start_sec)
    final_frame_index = frame_index_from_time_with_eof_clamp(decoder_session, command.end_sec) - 1
    if final_frame_index < first_frame_index:
        raise VideoDecodeFailure("clip contains no source frames in its half-open interval")

    # vf_fps selects the last source frame before the midpoint of each output
    # bin. PyNvVideoCodec maps a time to the following source index, hence -1.
    # Clamp to the source window for high output rates whose first midpoint can
    # fall before the first frame, and for the final bin at the endpoint.
    regular_frame_indices = [
        min(
            max(
                frame_index_from_time_with_eof_clamp(decoder_session, timestamp) - 1,
                first_frame_index,
            ),
            final_frame_index,
        )
        for timestamp in sampling_plan.regular_selection_timestamps
    ]
    frame_indices = [*regular_frame_indices, final_frame_index]
    return SelectedClipFrames(
        regular_timestamps=sampling_plan.regular_source_timestamps,
        regular_frame_indices=tuple(regular_frame_indices),
        unique_frame_indices=tuple(dict.fromkeys(frame_indices)),
        final_frame_index=final_frame_index,
        last_frame_label=sampling_plan.last_episode_timestamp,
    )


def decode_clip_with_session(
    command: DecodeClipCommand,
    decoder_session: VideoDecoderSession,
    *,
    jpeg_quality: int,
) -> DecodedClip:
    """Decode, sample, resize, and encode one request on a worker-owned session."""
    selected_frames = select_clip_frames(command, decoder_session)
    decoded_unique_frames = decoder_session.decode_frames_by_index(
        selected_frames.unique_frame_indices
    )
    jpeg_by_frame_index = {
        frame_index: encode_nv12_frame_as_jpeg(
            decoded_frame,
            max_dim=command.max_dim,
            jpeg_quality=jpeg_quality,
        )
        for frame_index, decoded_frame in zip(
            selected_frames.unique_frame_indices, decoded_unique_frames, strict=True
        )
    }

    regular_frames = [
        EncodedFrame(t_sec=timestamp, jpeg=jpeg_by_frame_index[frame_index])
        for timestamp, frame_index in zip(
            selected_frames.regular_timestamps,
            selected_frames.regular_frame_indices,
            strict=True,
        )
    ]
    last_frame = EncodedFrame(
        t_sec=selected_frames.last_frame_label,
        jpeg=jpeg_by_frame_index[selected_frames.final_frame_index],
    )
    return DecodedClip(frames=regular_frames, last_frame=last_frame)


@dataclass(frozen=True)
class _DecodeJob:
    command: DecodeClipCommand
    result: Future[DecodedClip]


class PersistentDecoderPool:
    """Round-robin per-GPU queues serviced by persistent GPU-pinned threads."""

    def __init__(
        self,
        config: DecoderServiceConfig,
        decoder_session_factory: DecoderSessionFactory | None = None,
    ) -> None:
        self._config = config
        self._decoder_session_factory = decoder_session_factory or (
            lambda gpu_id: NvCodecDecoderSession(gpu_id, config.decoder_cache_size)
        )
        self._gpu_queues = tuple(
            queue.Queue[_DecodeJob](maxsize=config.queue_capacity_per_gpu)
            for _gpu_id in range(config.gpu_count)
        )
        self._worker_threads: list[tuple[int, threading.Thread, threading.Event]] = []
        self._startup_errors: list[Exception] = []
        self._state_lock = threading.Lock()
        self._dispatch_lock = threading.Lock()
        self._shutdown_requested = threading.Event()
        self._next_gpu_index = 0
        self._started = False
        self._closed = False

    @property
    def config(self) -> DecoderServiceConfig:
        return self._config

    @property
    def queued_job_count(self) -> int:
        return sum(gpu_queue.qsize() for gpu_queue in self._gpu_queues)

    def start(self) -> None:
        startup_deadline = time.monotonic() + self._config.startup_timeout_seconds
        with self._state_lock:
            if self._started:
                return
            if self._closed:
                raise DecoderPoolUnavailable("decoder pool is closed")
            for gpu_id in range(self._config.gpu_count):
                for worker_ordinal in range(self._config.workers_per_gpu):
                    startup_complete = threading.Event()
                    worker_thread = threading.Thread(
                        target=self._run_worker,
                        args=(gpu_id, startup_complete),
                        name=f"nvdec-gpu-{gpu_id}-worker-{worker_ordinal}",
                        daemon=True,
                    )
                    self._worker_threads.append((gpu_id, worker_thread, startup_complete))
                    worker_thread.start()
            self._started = True

        for _gpu_id, _worker_thread, startup_complete in self._worker_threads:
            remaining_startup_seconds = max(0.0, startup_deadline - time.monotonic())
            if not startup_complete.wait(remaining_startup_seconds):
                self._abort_startup(startup_deadline)
                raise DecoderPoolUnavailable("timed out while starting NVDEC workers")
        if self._startup_errors:
            first_error = self._startup_errors[0]
            self._abort_startup(startup_deadline)
            raise DecoderPoolUnavailable(
                f"could not start NVDEC workers: {first_error}"
            ) from first_error

    def submit(self, command: DecodeClipCommand) -> Future[DecodedClip]:
        validate_decode_clip_command(command)
        result: Future[DecodedClip] = Future()
        decode_job = _DecodeJob(command=command, result=result)
        with self._state_lock:
            if not self._started or self._closed:
                raise DecoderPoolUnavailable("decoder pool is not running")
            with self._dispatch_lock:
                first_gpu_index = self._next_gpu_index
                self._next_gpu_index = (self._next_gpu_index + 1) % self._config.gpu_count
                for queue_offset in range(self._config.gpu_count):
                    gpu_index = (first_gpu_index + queue_offset) % self._config.gpu_count
                    try:
                        self._gpu_queues[gpu_index].put_nowait(decode_job)
                        return result
                    except queue.Full:
                        continue
        raise DecoderQueueFull("all GPU decode queues are full")

    def close(self) -> None:
        with self._state_lock:
            self._closed = True
            self._shutdown_requested.set()
        shutdown_deadline = time.monotonic() + self._config.shutdown_timeout_seconds
        self._join_workers_until(shutdown_deadline)

    def _abort_startup(self, startup_deadline: float) -> None:
        with self._state_lock:
            self._closed = True
            self._shutdown_requested.set()
        self._join_workers_until(startup_deadline)

    def _join_workers_until(self, deadline: float) -> None:
        for _gpu_id, worker_thread, _startup_complete in self._worker_threads:
            remaining_seconds = deadline - time.monotonic()
            if remaining_seconds <= 0:
                break
            worker_thread.join(remaining_seconds)
        alive_worker_names = [
            worker_thread.name
            for _gpu_id, worker_thread, _startup_complete in self._worker_threads
            if worker_thread.is_alive()
        ]
        if alive_worker_names:
            logger.warning(
                "NVDEC worker shutdown deadline expired; daemon workers still running: %s",
                ", ".join(alive_worker_names),
            )

    def _run_worker(self, gpu_id: int, startup_complete: threading.Event) -> None:
        decoder_session: VideoDecoderSession | None = None
        try:
            decoder_session = self._decoder_session_factory(gpu_id)
        except Exception as startup_error:
            with self._state_lock:
                self._startup_errors.append(startup_error)
            return
        finally:
            startup_complete.set()

        gpu_queue = self._gpu_queues[gpu_id]
        try:
            while True:
                try:
                    queue_item = gpu_queue.get(timeout=WORKER_QUEUE_POLL_INTERVAL_SECONDS)
                except queue.Empty:
                    if self._shutdown_requested.is_set():
                        return
                    continue
                try:
                    if not queue_item.result.set_running_or_notify_cancel():
                        continue
                    try:
                        decoded_clip = decode_clip_with_session(
                            queue_item.command,
                            decoder_session,
                            jpeg_quality=self._config.jpeg_quality,
                        )
                    except Exception as decode_error:
                        queue_item.result.set_exception(decode_error)
                    else:
                        queue_item.result.set_result(decoded_clip)
                finally:
                    gpu_queue.task_done()
        finally:
            decoder_session.close()
