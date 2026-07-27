"""Typed parsing of the export-spec JSON handed to the tool by the pareto ingest pipeline.

The spec is the single boundary between the Rust index build and this tool, so
everything is validated here into explicit types; the exporter itself never
touches raw dicts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


class SpecError(ValueError):
    """The spec JSON is missing a field or carries a value of the wrong shape."""


@dataclass(frozen=True)
class CameraSpec:
    """One camera to embed: its LeRobot key and the local preview mp4 to embed."""

    key: str
    video_path: Path


@dataclass(frozen=True)
class ExportSpec:
    """Everything needed to build one episode's recording."""

    application_id: str
    fps: float
    episode_index: int
    output_path: Path
    cameras: tuple[CameraSpec, ...]
    data_parquet_path: Path | None


def _require(payload: dict[str, object], field_name: str) -> object:
    if field_name not in payload:
        raise SpecError(f"spec is missing the required field {field_name!r}")
    return payload[field_name]


def _parse_camera(entry: object, ordinal: int) -> CameraSpec:
    if not isinstance(entry, dict):
        raise SpecError(f"cameras[{ordinal}] must be an object, got {type(entry).__name__}")
    key = entry.get("key")
    video_path = entry.get("video_path")
    if not isinstance(key, str) or not key:
        raise SpecError(f"cameras[{ordinal}].key must be a non-empty string")
    if not isinstance(video_path, str) or not video_path:
        raise SpecError(f"cameras[{ordinal}].video_path must be a non-empty string")
    return CameraSpec(key=key, video_path=Path(video_path))


def parse_spec(spec_json: str) -> ExportSpec:
    """Parses and validates the spec JSON; raises :class:`SpecError` on any defect."""
    try:
        payload = json.loads(spec_json)
    except json.JSONDecodeError as decode_error:
        raise SpecError(f"spec is not valid JSON: {decode_error}") from decode_error
    if not isinstance(payload, dict):
        raise SpecError(f"spec must be a JSON object, got {type(payload).__name__}")

    application_id = _require(payload, "application_id")
    if not isinstance(application_id, str) or not application_id:
        raise SpecError("application_id must be a non-empty string")

    fps = _require(payload, "fps")
    if isinstance(fps, bool) or not isinstance(fps, int | float):
        raise SpecError(f"fps must be a number, got {type(fps).__name__}")

    episode_index = _require(payload, "episode_index")
    if isinstance(episode_index, bool) or not isinstance(episode_index, int) or episode_index < 0:
        raise SpecError("episode_index must be a non-negative integer")

    output_path = _require(payload, "output_path")
    if not isinstance(output_path, str) or not output_path:
        raise SpecError("output_path must be a non-empty string")

    cameras_value = _require(payload, "cameras")
    if not isinstance(cameras_value, list):
        raise SpecError(f"cameras must be an array, got {type(cameras_value).__name__}")
    cameras = tuple(_parse_camera(entry, ordinal) for ordinal, entry in enumerate(cameras_value))

    data_parquet_value = payload.get("data_parquet_path")
    if data_parquet_value is not None and (
        not isinstance(data_parquet_value, str) or not data_parquet_value
    ):
        raise SpecError("data_parquet_path must be a non-empty string or null")

    return ExportSpec(
        application_id=application_id,
        fps=float(fps),
        episode_index=episode_index,
        output_path=Path(output_path),
        cameras=cameras,
        data_parquet_path=Path(data_parquet_value) if data_parquet_value is not None else None,
    )
