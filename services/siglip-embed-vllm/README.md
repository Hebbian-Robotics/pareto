# SigLIP vLLM embedding service

This image runs the pinned SigLIP checkpoint directly through vLLM's pooling
server. It exposes:

- `GET /health` and `GET /v1/models` for readiness and model discovery;
- OpenAI-compatible `POST /v1/embeddings` for text or token-ID inputs;
- Cohere-compatible `POST /v2/embed` for image data URIs;
- `POST /tokenize` for the model's tokenizer;
- `GET /metrics` for Prometheus.

The Rust embedding client calls `/v2/embed` directly for images. For text it
uses `/tokenize`, applies the checkpoint's pinned fixed-length token contract,
and sends the resulting token IDs to `/v1/embeddings`. This produces vectors
identical to the pinned fixed-length tokenizer contract while keeping vLLM as
the only service process.
The CPU ONNX query service already owns its tokenization and accepts raw text
through `/v1/embeddings`, so the Rust client uses its detailed `/health`
response to select the single-request path automatically.

## Build and run

The vLLM base is pinned in [`Dockerfile`](./Dockerfile), and the model revision
and tokenization constants come from the shared model manifest.

```bash
docker build -f services/siglip-embed-vllm/Dockerfile -t siglip-embed-vllm .
docker run --gpus all -p 8000:8000 siglip-embed-vllm
```

The image bakes the model weights and runs with Hugging Face offline mode, so a
cold container does not download model data. Set `VLLM_DATA_PARALLEL_SIZE` and
`VLLM_GPU_MEMORY_UTILIZATION` for the target hardware.

## Deployment contract

The served model name includes the pinned revision:
`<repository>@<revision>`. The Rust client requires that exact name from
`/v1/models` before sending any request, while index metadata retains the
stable `siglip/<repository>` identity. A manifest change therefore requires
rebuilding and deploying both this image and the Rust worker image.

Use separate compute for interactive text queries and bulk image ingestion
when their latency requirements differ. The production query plane uses the
standalone CPU ONNX service; this GPU service owns ingestion.
