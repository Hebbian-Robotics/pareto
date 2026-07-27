"""``rrd-export <spec.json>``: build one episode's Rerun recording.

The pareto ingest pipeline (Rust, ``pareto-index``) writes a spec JSON next to
the episode's materialized preview mp4s and shells out to this entry point,
exactly as it shells out to ffmpeg for the previews themselves. On success a
one-line JSON report is printed to stdout; on failure a message goes to stderr
and the exit code is non-zero.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from .export import ExportError, build_episode_recording
from .spec import SpecError, parse_spec
from .vectors import VectorColumnError


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="rrd-export",
        description=(
            "Build a Rerun recording (.rrd) for one LeRobot episode from its "
            "preview mp4s and data parquet, as described by a spec JSON."
        ),
    )
    parser.add_argument(
        "spec_path",
        type=Path,
        help="Path of the export-spec JSON (see rrd_export.spec.ExportSpec)",
    )
    arguments = parser.parse_args()

    try:
        spec_json = arguments.spec_path.read_text(encoding="utf-8")
    except OSError as read_error:
        print(f"rrd-export: cannot read spec {arguments.spec_path}: {read_error}", file=sys.stderr)
        return 2

    try:
        spec = parse_spec(spec_json)
    except SpecError as spec_error:
        print(f"rrd-export: invalid spec: {spec_error}", file=sys.stderr)
        return 2

    try:
        report = build_episode_recording(spec)
    except (ExportError, VectorColumnError) as export_error:
        print(f"rrd-export: {export_error}", file=sys.stderr)
        return 1

    print(json.dumps(dataclasses.asdict(report)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
