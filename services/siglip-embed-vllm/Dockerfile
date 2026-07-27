# syntax=docker/dockerfile:1.7

# v0.25.0 is the first evaluated release in this repository. It contains the
# native SiglipModel pooling implementation and the multimodal Cohere endpoint.
FROM vllm/vllm-openai:v0.25.0

WORKDIR /service

ENV SIGLIP_PORT=8000 \
    VLLM_DTYPE=bfloat16

COPY packages/pareto-siglip-model-manifest/src/pareto_siglip_model_manifest/manifest.json /service/model-manifest.json

# Bake the model weights into the image so Cloud Run instances start fast and
# fully offline (no ~3.5GB HuggingFace download per cold instance / scale-up).
# Kept before entrypoint edits so service-only changes never re-download it.
RUN python3 -c "import json; from huggingface_hub import snapshot_download; model = json.load(open('/service/model-manifest.json')); snapshot_download(model['repository'], revision=model['revision'])"
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY services/siglip-embed-vllm/entrypoint.sh ./entrypoint.sh
# SigLIP2's default HF chat template injects text tokens alongside the image,
# which vLLM's SigLIP pooling path rejects ("text-only or image-only, not
# both"). This basic template renders content verbatim (zero text tokens), so
# image-only /v2/embed requests get the empty token prompt SigLIP requires.
COPY services/siglip-embed-vllm/chat_template_basic.jinja ./chat_template_basic.jinja

RUN chmod 0755 ./entrypoint.sh

EXPOSE 8000

ENTRYPOINT ["/service/entrypoint.sh"]
