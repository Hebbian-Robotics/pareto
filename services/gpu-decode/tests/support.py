"""Deterministic decoder helpers used by behavior-focused tests."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np
from numpy.typing import NDArray

UnsignedByteArray = NDArray[np.uint8]


def solid_bgr_frame_to_nv12(
    *, width: int = 640, height: int = 480, bgr_color: tuple[int, int, int] = (30, 80, 180)
) -> UnsignedByteArray:
    bgr_frame = np.full((height, width, 3), bgr_color, dtype=np.uint8)
    i420_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2YUV_I420).reshape(-1)
    luma_size = width * height
    chroma_plane_size = luma_size // 4
    luma_plane = i420_frame[:luma_size].reshape(height, width)
    u_plane = i420_frame[luma_size : luma_size + chroma_plane_size]
    v_plane = i420_frame[luma_size + chroma_plane_size :]
    interleaved_chroma = np.empty(chroma_plane_size * 2, dtype=np.uint8)
    interleaved_chroma[0::2] = u_plane
    interleaved_chroma[1::2] = v_plane
    return np.vstack((luma_plane, interleaved_chroma.reshape(height // 2, width)))


@dataclass
class RecordingDecoderSession:
    gpu_id: int = 0
    frame_count: int = 12_000
    duration_sec: float = 400.0
    prepared_paths: list[str] = field(default_factory=list)
    lookup_timestamps: list[float] = field(default_factory=list)
    decoded_index_batches: list[list[int]] = field(default_factory=list)
    closed: bool = False

    def prepare_video(self, video_path: str) -> None:
        self.prepared_paths.append(video_path)

    def frame_index_from_time(self, time_sec: float) -> int:
        if time_sec >= self.duration_sec:
            raise RuntimeError("fake decoder cannot map a timestamp at or beyond EOF")
        self.lookup_timestamps.append(time_sec)
        return max(0, int(time_sec * 30.0))

    def decode_frames_by_index(self, frame_indices: Sequence[int]) -> list[UnsignedByteArray]:
        self.decoded_index_batches.append(list(frame_indices))
        return [
            solid_bgr_frame_to_nv12(
                width=320,
                height=240,
                bgr_color=(20 + self.gpu_id * 30, 80, 160),
            )
            for _frame_index in frame_indices
        ]

    def close(self) -> None:
        self.closed = True


class RecordingSessionFactory:
    def __init__(self) -> None:
        self.sessions: list[RecordingDecoderSession] = []
        self._lock = threading.Lock()

    def __call__(self, gpu_id: int) -> RecordingDecoderSession:
        session = RecordingDecoderSession(gpu_id=gpu_id)
        with self._lock:
            self.sessions.append(session)
        return session
