"""Builds one episode's Rerun recording (.rrd) from precomputed ingest artifacts.

What lands in the recording, all on the shared ``episode_time`` timeline
(seconds within the episode) — the SAME entity paths the retired Rust exporter
(``pareto-rerun``) used, so the viewer experience is unchanged:

* ``cameras/{camera}`` — the camera's top-rung preview mp4 embedded ONCE as a
  static :class:`rerun.AssetVideo`, plus a ``VideoFrameReference`` per encoded
  frame. No frame is decoded here; the viewer decodes the h264 on demand.
* ``state/{i}`` and ``action/{i}`` — one scalar series per vector dimension of
  the episode's ``observation.state`` / ``action`` parquet columns, frame ``k``
  placed at ``t = k / fps``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import rerun as rr

from .spec import CameraSpec, ExportSpec
from .vectors import EpisodeVectorColumns, read_episode_vector_columns

TIMELINE: str = "episode_time"
STATE_COLUMN: str = "observation.state"
ACTION_COLUMN: str = "action"
STATE_ENTITY_PREFIX: str = "state"
ACTION_ENTITY_PREFIX: str = "action"


class ExportError(RuntimeError):
    """The recording could not be built (unreadable video, empty episode, ...)."""


@dataclass(frozen=True)
class ExportReport:
    """What one export run produced (serialized to stdout as the tool's JSON report)."""

    output_path: str
    cameras: tuple[str, ...]
    video_frames_referenced: int
    state_dims: int
    action_dims: int


def camera_entity_path(camera_key: str) -> str:
    """Entity path for a camera: ``cameras/{sanitized}``.

    Matches the retired Rust exporter: ASCII alphanumerics, ``_`` and ``-`` are
    kept, everything else becomes ``_`` (``observation.images.up`` ->
    ``cameras/observation_images_up``).
    """
    sanitized = "".join(
        character if character.isascii() and (character.isalnum() or character in "_-") else "_"
        for character in camera_key
    )
    return f"cameras/{sanitized}"


def scalar_times_secs(row_count: int, fps: float) -> np.ndarray:
    """Episode-relative timestamps for the per-frame scalar rows.

    A non-positive or non-finite fps (malformed metadata) collapses every row to
    ``0.0`` rather than yielding infinities on the timeline — the same guard the
    Rust exporter applied.
    """
    if not np.isfinite(fps) or fps <= 0.0:
        return np.zeros(row_count, dtype=np.float64)
    return np.arange(row_count, dtype=np.float64) / fps


def _log_camera_video(recording: rr.RecordingStream, camera: CameraSpec) -> int:
    """Embeds one camera's preview mp4 as an AssetVideo plus its per-frame
    ``VideoFrameReference`` timeline; returns the number of frames referenced."""
    if not camera.video_path.is_file():
        raise ExportError(f"camera {camera.key!r}: video file not found: {camera.video_path}")
    entity_path = camera_entity_path(camera.key)
    video_asset = rr.AssetVideo(path=camera.video_path)
    frame_timestamps_nanos = np.asarray(video_asset.read_frame_timestamps_nanos(), dtype=np.int64)
    if frame_timestamps_nanos.size == 0:
        raise ExportError(f"camera {camera.key!r}: no video frames in {camera.video_path}")
    recording.log(entity_path, video_asset, static=True)
    recording.send_columns(
        entity_path,
        indexes=[rr.TimeColumn(TIMELINE, duration=frame_timestamps_nanos * 1e-9)],
        columns=rr.VideoFrameReference.columns_nanos(frame_timestamps_nanos),
    )
    return int(frame_timestamps_nanos.size)


def _send_vector_dimension_series(
    recording: rr.RecordingStream,
    entity_prefix: str,
    rows: list[list[float]],
    fps: float,
) -> int:
    """Sends one scalar series per vector dimension (``{prefix}/{i}``); returns
    the dimension count of the first row (0 when the column is empty).

    Rows shorter than the first row's dimensionality simply contribute no value
    to the missing dimensions (ragged data is tolerated, never an error).
    """
    if not rows:
        return 0
    dimension_count = len(rows[0])
    all_times = scalar_times_secs(len(rows), fps)
    for dimension_index in range(dimension_count):
        times: list[float] = []
        values: list[float] = []
        for row_ordinal, row in enumerate(rows):
            if dimension_index < len(row):
                times.append(float(all_times[row_ordinal]))
                values.append(float(row[dimension_index]))
        if not values:
            continue
        recording.send_columns(
            f"{entity_prefix}/{dimension_index}",
            indexes=[rr.TimeColumn(TIMELINE, duration=np.asarray(times, dtype=np.float64))],
            columns=rr.Scalars.columns(scalars=np.asarray(values, dtype=np.float64)),
        )
    return dimension_count


def build_episode_recording(spec: ExportSpec) -> ExportReport:
    """Writes the recording described by ``spec`` to ``spec.output_path``.

    Raises :class:`ExportError` when a camera video is unreadable or when the
    episode carries nothing at all to record (no video frames and no
    state/action rows).
    """
    vector_columns: EpisodeVectorColumns = (
        read_episode_vector_columns(
            spec.data_parquet_path,
            spec.episode_index,
            (STATE_COLUMN, ACTION_COLUMN),
        )
        if spec.data_parquet_path is not None
        else EpisodeVectorColumns(rows_by_column={})
    )

    recording = rr.RecordingStream(spec.application_id)
    recording.save(spec.output_path)

    cameras_logged: list[str] = []
    video_frames_referenced = 0
    for camera in spec.cameras:
        video_frames_referenced += _log_camera_video(recording, camera)
        cameras_logged.append(camera.key)

    state_rows = vector_columns.rows_by_column.get(STATE_COLUMN, [])
    action_rows = vector_columns.rows_by_column.get(ACTION_COLUMN, [])
    state_dims = _send_vector_dimension_series(recording, STATE_ENTITY_PREFIX, state_rows, spec.fps)
    action_dims = _send_vector_dimension_series(
        recording, ACTION_ENTITY_PREFIX, action_rows, spec.fps
    )

    recording.flush()
    # Disconnecting releases the file sink so the .rrd footer is written before
    # the caller reads the bytes back.
    recording.disconnect()

    if video_frames_referenced == 0 and state_dims == 0 and action_dims == 0:
        raise ExportError(
            f"episode {spec.episode_index} has no camera video and no "
            f"{STATE_COLUMN!r}/{ACTION_COLUMN!r} rows: nothing to export"
        )

    return ExportReport(
        output_path=str(spec.output_path),
        cameras=tuple(cameras_logged),
        video_frames_referenced=video_frames_referenced,
        state_dims=state_dims,
        action_dims=action_dims,
    )
