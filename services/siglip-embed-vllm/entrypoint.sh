#!/usr/bin/env bash

set -euo pipefail

MODEL_MANIFEST_PATH="/service/model-manifest.json"
MODEL_ID="$(python3 -c "import json; print(json.load(open('${MODEL_MANIFEST_PATH}'))['repository'])")"
MODEL_REVISION="$(python3 -c "import json; print(json.load(open('${MODEL_MANIFEST_PATH}'))['revision'])")"
SERVED_MODEL_NAME="${MODEL_ID}@${MODEL_REVISION}"

exec vllm serve "${MODEL_ID}" \
    --revision "${MODEL_REVISION}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --host "${VLLM_HOST:-0.0.0.0}" \
    --port "${SIGLIP_PORT:-8000}" \
    --runner pooling \
    --chat-template /service/chat_template_basic.jinja \
    --trust-remote-code \
    --dtype "${VLLM_DTYPE:-bfloat16}" \
    --data-parallel-size "${VLLM_DATA_PARALLEL_SIZE:-1}" \
    --max-model-len 64 \
    --max-num-seqs "${VLLM_MAX_NUM_SEQS:-128}" \
    --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.90}"
