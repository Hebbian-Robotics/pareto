"""Behavior of the spec-JSON boundary: valid specs parse into typed values,
defective specs fail with a clear SpecError."""

import json
from pathlib import Path

import pytest

from rrd_export.spec import SpecError, parse_spec

VALID_SPEC = {
    "application_id": "pareto/my_dataset/episode_3",
    "fps": 30.0,
    "episode_index": 3,
    "output_path": "/tmp/episode.rrd",
    "cameras": [{"key": "observation.images.up", "video_path": "/tmp/up.mp4"}],
    "data_parquet_path": "/data/file-000.parquet",
}


def test_valid_spec_parses_into_typed_values() -> None:
    spec = parse_spec(json.dumps(VALID_SPEC))
    assert spec.application_id == "pareto/my_dataset/episode_3"
    assert spec.fps == 30.0
    assert spec.episode_index == 3
    assert spec.output_path == Path("/tmp/episode.rrd")
    assert len(spec.cameras) == 1
    assert spec.cameras[0].key == "observation.images.up"
    assert spec.cameras[0].video_path == Path("/tmp/up.mp4")
    assert spec.data_parquet_path == Path("/data/file-000.parquet")


def test_data_parquet_path_may_be_null_for_imagery_only_episodes() -> None:
    spec_payload = {**VALID_SPEC, "data_parquet_path": None}
    spec = parse_spec(json.dumps(spec_payload))
    assert spec.data_parquet_path is None


def test_missing_required_field_is_a_spec_error() -> None:
    for required_field in ("application_id", "fps", "episode_index", "output_path", "cameras"):
        defective = {key: value for key, value in VALID_SPEC.items() if key != required_field}
        with pytest.raises(SpecError, match=required_field):
            parse_spec(json.dumps(defective))


def test_non_json_input_is_a_spec_error() -> None:
    with pytest.raises(SpecError, match="not valid JSON"):
        parse_spec("this is not json")


def test_negative_episode_index_is_rejected() -> None:
    with pytest.raises(SpecError, match="episode_index"):
        parse_spec(json.dumps({**VALID_SPEC, "episode_index": -1}))


def test_camera_entry_without_a_key_is_rejected() -> None:
    with pytest.raises(SpecError, match=r"cameras\[0\]"):
        parse_spec(json.dumps({**VALID_SPEC, "cameras": [{"video_path": "/tmp/up.mp4"}]}))
