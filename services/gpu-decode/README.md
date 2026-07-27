# gpu-decode

`gpu-decode` is Pareto's persistent NVIDIA media sidecar. It owns three GPU
operations:

- indexed clip sampling with NVDEC;
- aligned video conversion with NVDEC, CUDA resize, and NVENC;
- episode ordering with PCA and HDBSCAN over an existing Pareto index.

Embedding is not part of this service. Pareto sends all image and text
embedding to the configured vLLM SigLIP service.

## API

`GET /health` reports the resolved decoder pool and whether aligned conversion
is enabled:

```json
{
  "status": "ok",
  "gpu_count": 8,
  "workers_per_gpu": 2,
  "worker_count": 16,
  "queued_jobs": 0,
  "transcode_ready": true
}
```

`POST /decode/clip` samples an explicit source-timestamp plan from one local
video. The caller and sidecar must see the video at the same absolute path.

```json
{
  "video_path": "/var/tmp/pareto-cache/camera.mp4",
  "start_sec": 32.0,
  "end_sec": 48.0,
  "max_dim": 384,
  "sampling_plan": {
    "regular_source_timestamps": [32.0, 33.0],
    "regular_selection_timestamps": [0.0, 1.0],
    "last_episode_timestamp": 15.9666666667
  }
}
```

The response contains JPEG bytes encoded as base64 for every regular frame and
the requested final frame. Requests are limited to 4,096 regular frames and
partitioned into native NVDEC batches of at most 512 frames.

`POST /transcode/aligned` is the mandatory-GPU media primitive used by durable
dataset conversion jobs:

```json
{
  "video_path": "/var/tmp/pareto-gpu-conversion/source-left_wrist.mp4",
  "output_annex_b_path": "/var/tmp/pareto-gpu-conversion/aligned-left_wrist.h264",
  "source_frame_indices": [0, 1, 1, 3],
  "target_width": 640,
  "target_height": 480,
  "fps": 30,
  "gpu_id": 0,
  "constant_quality": 28,
  "preset": "P1",
  "batch_size": 64
}
```

The source-frame sequence may duplicate or drop frames for monotonic timeline
alignment. Unique frames are decoded with NVDEC, copied into owned CUDA tensors,
resized on CUDA, and encoded with NVENC. Uncompressed pixels do not cross PCIe.
The caller performs compressed-packet container muxing.

The endpoint is enabled only when `GPU_DECODE_TRANSCODE_ROOT` names an existing
directory. Both paths in a request must resolve beneath that root. Invalid
requests return `400`, bad media returns `422`, and transient GPU resource
failures return `503` so the conversion worker can retry them.

`POST /cluster` accepts an index URI and optional task label per episode. It
returns the complete HDBSCAN ordering sidecar payload; the Rust backfill remains
the only writer of `curation/ordering.json`.

## Configuration

[`app/config.py`](./app/config.py) is the canonical environment-variable and
default reference. Deployment overrides belong in the scheduler configuration
or Batch payload renderer, depending on the worker plane.

## Deployment

Run the sidecar on the same machine as its media worker and mount the same
scratch directory at the same absolute path in both containers. Elastic Google
Batch workers can render this sidecar through
[`crates/fleet/src/batch_payload.rs`](../../crates/fleet/src/batch_payload.rs);
other schedulers should preserve the same local-network and shared-path
contract.

```bash
docker build -f services/gpu-decode/Dockerfile -t pareto-gpu-decode .
docker run --rm --gpus all -p 127.0.0.1:8010:8010 pareto-gpu-decode
curl -fsS http://127.0.0.1:8010/health
```

## Checks

Run the shared Python quality gates from
[`CONTRIBUTING.md`](../../CONTRIBUTING.md), then `uv run pytest` in this
directory.
