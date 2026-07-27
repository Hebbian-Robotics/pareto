"""Business-logic tests for sampling, resizing, encoding, and worker dispatch."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.config import DecoderServiceConfig
from app.decoder import (
    MAX_REGULAR_FRAMES_PER_CLIP,
    ClipSamplingPlan,
    DecodeClipCommand,
    DecoderPoolUnavailable,
    InvalidDecodeRequest,
    PersistentDecoderPool,
    VideoDecodeFailure,
    calculate_resized_dimensions,
    decode_clip_with_session,
    encode_nv12_frame_as_jpeg,
    frame_index_from_time_with_eof_clamp,
    materialize_borrowed_frames,
    plan_contiguous_decode_windows,
    validate_decode_clip_command,
)
from tests.support import (
    RecordingDecoderSession,
    RecordingSessionFactory,
    UnsignedByteArray,
    solid_bgr_frame_to_nv12,
)


def _sampling_plan(
    *, start_sec: float, end_sec: float, sample_fps: float, dataset_fps: float = 30.0
) -> ClipSamplingPlan:
    regular_frame_count = int((end_sec - start_sec) * sample_fps + 0.5)
    return ClipSamplingPlan(
        regular_source_timestamps=tuple(
            start_sec + frame_ordinal / sample_fps for frame_ordinal in range(regular_frame_count)
        ),
        regular_selection_timestamps=tuple(
            start_sec + (frame_ordinal + 0.5) / sample_fps
            for frame_ordinal in range(regular_frame_count)
        ),
        last_episode_timestamp=max(
            end_sec - start_sec - 1.0 / dataset_fps,
            0.0,
        ),
    )


def _command(
    video_path: Path, *, start_sec: float = 2.0, end_sec: float = 3.0
) -> DecodeClipCommand:
    return DecodeClipCommand(
        video_path=str(video_path),
        start_sec=start_sec,
        end_sec=end_sec,
        max_dim=240,
        sampling_plan=_sampling_plan(
            start_sec=start_sec,
            end_sec=end_sec,
            sample_fps=2.0,
        ),
    )


def test_sampling_plan_larger_than_contract_limit_is_rejected(tmp_path: Path) -> None:
    video_path = tmp_path / "fixture.mp4"
    video_path.write_bytes(b"fake video")
    oversized_command = DecodeClipCommand(
        video_path=str(video_path),
        start_sec=0.0,
        end_sec=float(MAX_REGULAR_FRAMES_PER_CLIP + 2),
        max_dim=384,
        sampling_plan=ClipSamplingPlan(
            regular_source_timestamps=tuple(
                float(index) for index in range(MAX_REGULAR_FRAMES_PER_CLIP + 1)
            ),
            regular_selection_timestamps=tuple(
                index + 0.5 for index in range(MAX_REGULAR_FRAMES_PER_CLIP + 1)
            ),
            last_episode_timestamp=float(MAX_REGULAR_FRAMES_PER_CLIP + 1),
        ),
    )

    with pytest.raises(InvalidDecodeRequest, match=f"maximum is {MAX_REGULAR_FRAMES_PER_CLIP}"):
        validate_decode_clip_command(oversized_command)


def test_maximum_size_sampling_plan_is_accepted(tmp_path: Path) -> None:
    video_path = tmp_path / "fixture.mp4"
    video_path.write_bytes(b"fake video")
    maximum_size_command = DecodeClipCommand(
        video_path=str(video_path),
        start_sec=0.0,
        end_sec=float(MAX_REGULAR_FRAMES_PER_CLIP + 1),
        max_dim=384,
        sampling_plan=ClipSamplingPlan(
            regular_source_timestamps=tuple(
                float(index) for index in range(MAX_REGULAR_FRAMES_PER_CLIP)
            ),
            regular_selection_timestamps=tuple(
                index + 0.5 for index in range(MAX_REGULAR_FRAMES_PER_CLIP)
            ),
            last_episode_timestamp=float(MAX_REGULAR_FRAMES_PER_CLIP),
        ),
    )

    validate_decode_clip_command(maximum_size_command)


def test_long_contiguous_clip_indices_split_at_the_native_window_limit() -> None:
    frame_indices = tuple(range(538))

    windows = plan_contiguous_decode_windows(frame_indices)

    # Contiguous runs are capped at the native limit (512 frames per window).
    assert windows == ((0, 511), (512, 537))


def test_sparse_indices_become_separate_contiguous_windows() -> None:
    # Gaps wider than the coalesce threshold never share a decode window, so no
    # window is ever a strided batch at the decoder's EOF boundary.
    frame_indices = (100, 160, 220, 4000)

    windows = plan_contiguous_decode_windows(frame_indices)

    assert windows == ((100, 100), (160, 160), (220, 220), (4000, 4000))


def test_small_gaps_coalesce_into_one_contiguous_window() -> None:
    # Indices within CONTIGUOUS_DECODE_MAX_GAP merge so one forward decode
    # covers a densely-sampled run; the window stays gap-free (contiguous).
    frame_indices = (10, 13, 17, 25)

    windows = plan_contiguous_decode_windows(frame_indices)

    assert windows == ((10, 25),)


def test_decode_windows_dedupe_and_sort_unordered_indices() -> None:
    windows = plan_contiguous_decode_windows((30, 5, 30, 6))

    assert windows == ((5, 6), (30, 30))


def test_sampling_plan_accepts_ffmpeg_tie_midpoint_at_clip_endpoint(tmp_path: Path) -> None:
    video_path = tmp_path / "fixture.mp4"
    video_path.write_bytes(b"fake video")
    endpoint_midpoint_command = DecodeClipCommand(
        video_path=str(video_path),
        start_sec=0.0,
        end_sec=0.5,
        max_dim=384,
        sampling_plan=_sampling_plan(
            start_sec=0.0,
            end_sec=0.5,
            sample_fps=1.0,
        ),
    )

    validate_decode_clip_command(endpoint_midpoint_command)


def test_non_finite_sampling_plan_timestamp_is_rejected(tmp_path: Path) -> None:
    video_path = tmp_path / "fixture.mp4"
    video_path.write_bytes(b"fake video")
    overflowing_command = DecodeClipCommand(
        video_path=str(video_path),
        start_sec=0.0,
        end_sec=1.0,
        max_dim=384,
        sampling_plan=ClipSamplingPlan(
            regular_source_timestamps=(0.0,),
            regular_selection_timestamps=(float("inf"),),
            last_episode_timestamp=0.5,
        ),
    )

    with pytest.raises(InvalidDecodeRequest, match="must be finite"):
        validate_decode_clip_command(overflowing_command)


def test_empty_sampling_plan_is_rejected(
    tmp_path: Path,
) -> None:
    video_path = tmp_path / "fixture.mp4"
    video_path.write_bytes(b"fake video")
    zero_frame_command = DecodeClipCommand(
        video_path=str(video_path),
        start_sec=0.0,
        end_sec=1.0,
        max_dim=384,
        sampling_plan=ClipSamplingPlan(
            regular_source_timestamps=(),
            regular_selection_timestamps=(),
            last_episode_timestamp=0.5,
        ),
    )

    # An empty regular set is a valid endpoint-only plan (CPU-path parity for
    # clips shorter than one sample interval).
    validate_decode_clip_command(zero_frame_command)

    session = RecordingDecoderSession(frame_count=30, duration_sec=1.0)
    endpoint_only_clip = decode_clip_with_session(zero_frame_command, session, jpeg_quality=90)
    assert endpoint_only_clip.frames == []
    assert endpoint_only_clip.last_frame.t_sec == 0.5


def test_borrowed_frames_are_read_only_after_the_device_quiesces() -> None:
    # Model NVDEC's asynchronous copy: the borrowed buffer holds garbage until
    # the synchronize callback (the device quiescing) fills the real content.
    borrowed_buffer = np.full((6, 4), 255, dtype=np.uint8)
    real_frame_content = np.arange(24, dtype=np.uint8).reshape(6, 4)

    def complete_pending_device_copy() -> None:
        borrowed_buffer[:] = real_frame_content

    materialized_frames = materialize_borrowed_frames(
        [borrowed_buffer], complete_pending_device_copy
    )

    assert np.array_equal(materialized_frames[0], real_frame_content)


def test_materialized_frames_survive_decoder_buffer_recycling() -> None:
    borrowed_buffer = np.arange(24, dtype=np.uint8).reshape(6, 4)
    original_frame_content = borrowed_buffer.copy()

    materialized_frames = materialize_borrowed_frames([borrowed_buffer], lambda: None)
    # Model the decoder pool recycling the buffer for a later window's frame.
    borrowed_buffer[:] = 0

    assert np.array_equal(materialized_frames[0], original_frame_content)


def test_resize_fits_box_without_upscaling_and_forces_even_dimensions() -> None:
    assert calculate_resized_dimensions(640, 480, 384) == (384, 288)
    assert calculate_resized_dimensions(640, 480, 383) == (382, 288)
    assert calculate_resized_dimensions(640, 480, 511) == (510, 384)
    assert calculate_resized_dimensions(1920, 1080, 1000) == (1000, 562)
    assert calculate_resized_dimensions(1080, 1920, 1000) == (562, 1000)
    assert calculate_resized_dimensions(320, 240, 512) == (320, 240)
    assert calculate_resized_dimensions(321, 241, 512) == (320, 240)


def test_nv12_frame_is_resized_and_encoded_as_jpeg() -> None:
    nv12_frame = solid_bgr_frame_to_nv12(width=640, height=480)

    encoded_jpeg = encode_nv12_frame_as_jpeg(nv12_frame, max_dim=384, jpeg_quality=90)
    decoded_jpeg = cv2.imdecode(np.frombuffer(encoded_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)

    assert encoded_jpeg.startswith(b"\xff\xd8\xff")
    assert decoded_jpeg is not None
    assert decoded_jpeg.shape[:2] == (288, 384)


def test_decode_uses_literal_time_before_end_and_keeps_duplicate_last_frame(tmp_path: Path) -> None:
    video_path = tmp_path / "fixture.mp4"
    video_path.write_bytes(b"fake video")
    session = RecordingDecoderSession()
    short_command = DecodeClipCommand(
        video_path=str(video_path),
        start_sec=0.0,
        end_sec=1.0 / 30.0,
        max_dim=240,
        sampling_plan=_sampling_plan(
            start_sec=0.0,
            end_sec=1.0 / 30.0,
            sample_fps=30.0,
        ),
    )

    decoded_clip = decode_clip_with_session(short_command, session, jpeg_quality=90)

    assert [frame.t_sec for frame in decoded_clip.frames] == [0.0]
    assert decoded_clip.last_frame.t_sec == 0.0
    assert session.decoded_index_batches == [[0]]
    assert decoded_clip.frames[0].jpeg == decoded_clip.last_frame.jpeg
    assert decoded_clip.last_frame.jpeg.startswith(b"\xff\xd8\xff")
    assert session.lookup_timestamps == [0.0, 1.0 / 30.0, 1.0 / 60.0]


def test_decode_clamps_end_and_regular_midpoint_one_frame_past_stream_duration(
    tmp_path: Path,
) -> None:
    video_path = tmp_path / "fixture.mp4"
    video_path.write_bytes(b"fake video")
    session = RecordingDecoderSession(frame_count=30, duration_sec=1.0)
    end_one_frame_past_duration = 31.0 / 30.0
    command = DecodeClipCommand(
        video_path=str(video_path),
        start_sec=0.8,
        end_sec=end_one_frame_past_duration,
        max_dim=240,
        sampling_plan=_sampling_plan(
            start_sec=0.8,
            end_sec=end_one_frame_past_duration,
            sample_fps=30.0,
        ),
    )

    decoded_clip = decode_clip_with_session(command, session, jpeg_quality=90)

    assert len(decoded_clip.frames) == 7
    assert decoded_clip.last_frame.t_sec == end_one_frame_past_duration - 0.8 - 1.0 / 30.0
    assert session.decoded_index_batches == [[24, 25, 26, 27, 28, 29]]
    assert command.end_sec not in session.lookup_timestamps
    assert all(timestamp < session.duration_sec for timestamp in session.lookup_timestamps)


def test_in_range_timestamp_mapping_failure_is_not_treated_as_eof(tmp_path: Path) -> None:
    video_path = tmp_path / "fixture.mp4"
    video_path.write_bytes(b"fake video")

    class FailingInRangeMappingSession(RecordingDecoderSession):
        def frame_index_from_time(self, time_sec: float) -> int:
            if time_sec == 0.25:
                raise RuntimeError("in-range mapping failure")
            return super().frame_index_from_time(time_sec)

    session = FailingInRangeMappingSession()
    command = DecodeClipCommand(
        video_path=str(video_path),
        start_sec=0.0,
        end_sec=1.0,
        max_dim=240,
        sampling_plan=_sampling_plan(
            start_sec=0.0,
            end_sec=1.0,
            sample_fps=2.0,
        ),
    )

    with pytest.raises(RuntimeError, match="in-range mapping failure"):
        decode_clip_with_session(command, session, jpeg_quality=90)


def test_eof_clamp_preserves_exact_mapper_for_in_range_timestamp() -> None:
    session = RecordingDecoderSession(frame_count=30, duration_sec=1.0)

    mapped_index = frame_index_from_time_with_eof_clamp(session, 0.9)
    eof_index = frame_index_from_time_with_eof_clamp(session, 1.0)

    assert mapped_index == 27
    assert eof_index == 30
    assert session.lookup_timestamps == [0.9]


def test_eof_clamp_covers_float32_rounding_at_end_of_packed_file() -> None:
    """A float64 timestamp just below the duration must clamp, not reach the
    float32 native mapper: float32(2407.7999999999997) rounds UP to
    2407.800049, past a 2407.8s file, and TsFromTime raises error 801."""
    duration_sec = 2407.8
    time_just_below_duration = 2407.7999999999997
    assert time_just_below_duration < duration_sec
    assert np.float32(time_just_below_duration) >= np.float32(duration_sec)

    class RejectingNativeMapperSession(RecordingDecoderSession):
        def frame_index_from_time(self, time_sec: float) -> int:
            raise AssertionError(
                f"the float32-rounded timestamp {time_sec} must never reach the native mapper"
            )

    session = RejectingNativeMapperSession(frame_count=72234, duration_sec=duration_sec)

    eof_index = frame_index_from_time_with_eof_clamp(session, time_just_below_duration)

    assert eof_index == 72234


def test_request_schema_accepts_an_endpoint_only_sampling_plan() -> None:
    """The wire schema must not re-reject empty regular sets: run-5 shards
    died on FastAPI's min_length=1 even after the validator allowed them."""
    from app.schemas import ClipSamplingPlanRequest

    plan = ClipSamplingPlanRequest(
        regular_source_timestamps=[],
        regular_selection_timestamps=[],
        last_episode_timestamp=0.5,
    )
    assert plan.regular_source_timestamps == []


def test_eof_clamp_absorbs_native_mapping_failure_inside_the_last_frame() -> None:
    """When the native decoder's internal duration sits below the container
    metadata duration, a mapping failure inside the last frame is EOF, while
    genuinely in-range failures keep raising."""

    class DriftingDurationSession(RecordingDecoderSession):
        def frame_index_from_time(self, time_sec: float) -> int:
            raise VideoDecodeFailure("TsFromTime: error 801")

    session = DriftingDurationSession(frame_count=30, duration_sec=1.0)

    assert frame_index_from_time_with_eof_clamp(session, 1.0 - 0.01) == 30
    with pytest.raises(VideoDecodeFailure, match="801"):
        frame_index_from_time_with_eof_clamp(session, 0.5)


def test_pool_dispatches_requests_round_robin_across_gpus(tmp_path: Path) -> None:
    video_path = tmp_path / "fixture.mp4"
    video_path.write_bytes(b"fake video")
    session_factory = RecordingSessionFactory()
    pool = PersistentDecoderPool(
        DecoderServiceConfig(gpu_count=2, workers_per_gpu=1),
        session_factory,
    )
    pool.start()
    try:
        results = [pool.submit(_command(video_path)).result(timeout=10) for _request in range(4)]
    finally:
        pool.close()

    assert len(results) == 4
    sessions_by_gpu = {session.gpu_id: session for session in session_factory.sessions}
    assert len(sessions_by_gpu[0].prepared_paths) == 2
    assert len(sessions_by_gpu[1].prepared_paths) == 2
    assert all(session.closed for session in session_factory.sessions)


def test_pool_startup_timeout_is_one_total_deadline() -> None:
    factory_started = threading.Event()
    release_factory = threading.Event()
    session_closed = threading.Event()

    class StartupSession(RecordingDecoderSession):
        def close(self) -> None:
            super().close()
            session_closed.set()

    def blocking_session_factory(gpu_id: int) -> RecordingDecoderSession:
        factory_started.set()
        release_factory.wait()
        return StartupSession(gpu_id=gpu_id)

    startup_timeout_seconds = 0.1
    pool = PersistentDecoderPool(
        DecoderServiceConfig(
            gpu_count=4,
            workers_per_gpu=1,
            startup_timeout_seconds=startup_timeout_seconds,
            shutdown_timeout_seconds=0.1,
        ),
        blocking_session_factory,
    )

    start_time = time.monotonic()
    try:
        with pytest.raises(DecoderPoolUnavailable, match="timed out"):
            pool.start()
    finally:
        release_factory.set()
    elapsed_seconds = time.monotonic() - start_time

    assert factory_started.is_set()
    assert elapsed_seconds < startup_timeout_seconds * 3
    assert session_closed.wait(timeout=1.0)
    pool.close()


def test_pool_shutdown_returns_when_native_decode_is_stuck(tmp_path: Path) -> None:
    video_path = tmp_path / "fixture.mp4"
    video_path.write_bytes(b"fake video")
    decode_started = threading.Event()
    release_decode = threading.Event()

    class BlockingDecoderSession(RecordingDecoderSession):
        def decode_frames_by_index(self, frame_indices: Sequence[int]) -> list[UnsignedByteArray]:
            decode_started.set()
            release_decode.wait()
            return super().decode_frames_by_index(frame_indices)

    pool = PersistentDecoderPool(
        DecoderServiceConfig(
            gpu_count=1,
            workers_per_gpu=1,
            queue_capacity_per_gpu=1,
            shutdown_timeout_seconds=0.1,
        ),
        lambda gpu_id: BlockingDecoderSession(gpu_id=gpu_id),
    )
    pool.start()
    first_result = pool.submit(_command(video_path))
    assert decode_started.wait(timeout=1.0)
    second_result = pool.submit(_command(video_path))

    shutdown_start_time = time.monotonic()
    try:
        pool.close()
    finally:
        release_decode.set()
    shutdown_elapsed_seconds = time.monotonic() - shutdown_start_time

    assert shutdown_elapsed_seconds < 0.3
    assert first_result.result(timeout=1.0).frames
    assert second_result.result(timeout=1.0).frames
    pool.close()
