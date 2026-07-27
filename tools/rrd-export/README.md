# rrd-export

Builds one LeRobot episode's [Rerun](https://rerun.io) recording (`.rrd`) at
**pareto ingest time**, replacing the old in-workspace Rust `rerun` SDK build
(which dominated workspace compile time). No video frame is decoded: each
camera's already-encoded top-rung preview mp4 is embedded as a Rerun
`AssetVideo` with a per-frame `VideoFrameReference` timeline, and the episode's
`observation.state` / `action` parquet columns become per-dimension scalar
series — all on the shared `episode_time` timeline, with the same entity paths
the Rust exporter used (`cameras/{camera}`, `state/{i}`, `action/{i}`).

## Usage

The pareto index pipeline invokes this tool per episode (like it shells out to
ffmpeg) when `PARETO_RRD_EXPORT=1` (or `pareto index --rrd-export`) is set,
writing the resulting sidecar to `assets/rrd/ep{episode:05}.rrd` under the
index root. The server then serves the precomputed bytes from
`GET /api/episodes/{dataset_id}/{episode_index}/rerun.rrd`.

Manual invocation:

```bash
uv run rrd-export /path/to/spec.json
```

The spec JSON (see `rrd_export/spec.py`):

```json
{
  "application_id": "pareto/my_dataset/episode_3",
  "fps": 30.0,
  "episode_index": 3,
  "output_path": "/tmp/episode.rrd",
  "cameras": [
    { "key": "observation.images.up", "video_path": "/tmp/ep00003-up-720p.mp4" }
  ],
  "data_parquet_path": "/data/my_dataset/data/chunk-000/file-000.parquet"
}
```

On success a one-line JSON report is printed to stdout. The pareto pipeline
resolves the command from `PARETO_RRD_EXPORT_CMD` (default `rrd-export`, e.g.
set it to `uv run --project tools/rrd-export rrd-export` to run from the repo).

## Development

Run `uv sync --all-groups`, the shared Python quality gates from
[`CONTRIBUTING.md`](../../CONTRIBUTING.md), and `uv run pytest` in this
directory.
