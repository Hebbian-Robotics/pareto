# GPU decode benchmark

This harness measures the complete sampled-frame path for the same clip jobs:

- CPU: two ffmpeg processes per clip (regular fps sampling plus literal last
  frame), resize, JPEG encode, and file output;
- GPU: HTTP/JSON/base64, persistent NVDEC, host NV12 transfer, NV12-to-BGR,
  resize, JPEG encode, response parsing;
- NVDEC utilization: optional `nvidia-smi dmon -s u` capture during the GPU
  measurement.

Run the sidecar on the GPU VM first. The benchmark process and container must
see `/var/tmp/bench` at the same absolute path.

```bash
cd services/gpu-decode
uv run python -m benchmarks.benchmark \
  --video-directory /var/tmp/bench \
  --ffmpeg /var/tmp/ffmpeg-master-latest-linux64-gpl/bin/ffmpeg \
  --endpoint http://127.0.0.1:8010 \
  --clips-per-video 8 \
  --clip-duration 16 \
  --sample-fps 6.5 \
  --dataset-fps 30 \
  --cpu-concurrency 32 \
  --sidecar-concurrency 32 \
  --warmup-clips 16 \
  --dmon-output benchmarks/results/nvdec-dmon.txt \
  --output benchmarks/results/throughput.json
```

The default 16-clip warm-up is outside the measured interval. Size it to touch
every persistent decoder worker in the deployment and warm the CPU path's
filesystem cache. The command fails if measured CPU and sidecar
frame totals differ. The JSON report records the warm-up count, sampled JPEG
frames/s, and GPU/CPU speedup. Inspect the `dec` column in the dmon output to
confirm that NVDEC is active across the expected GPUs; CUDA `sm` utilization
should remain low enough for the co-located SigLIP service.
