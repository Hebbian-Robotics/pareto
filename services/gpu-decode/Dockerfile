# syntax=docker/dockerfile:1.7

FROM vllm/vllm-openai:v0.25.0

# PyNvVideoCodec imports both NVIDIA driver libraries, and the NVENC aligned
# transcode path uses torch for CUDA resize and surface packing. The NVIDIA
# container runtime reads this image-level default and mounts libnvcuvid plus
# libnvidia-encode with --gpus.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    HF_HOME=/opt/huggingface \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never

COPY --from=ghcr.io/astral-sh/uv:0.11.29 /uv /uvx /bin/

WORKDIR /app

COPY services/gpu-decode/pyproject.toml services/gpu-decode/uv.lock services/gpu-decode/.python-version ./
COPY services/gpu-decode/packages ./packages
# `uv sync` (not export + pip install): the lock records which registry each
# package comes from (torch from pytorch-cu130, triton from PyPI), which a
# flat requirements.txt cannot express — the same package name exists on both
# indexes with different wheel hashes. UV_PROJECT_ENVIRONMENT targets the base
# image's system interpreter; --inexact leaves the base image's preinstalled
# packages alone.
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_PROJECT_ENVIRONMENT=/usr \
    uv sync --locked --inexact --no-dev --extra transcode

RUN useradd --create-home --system --uid 10001 appuser

COPY services/gpu-decode/app ./app

USER appuser
EXPOSE 8010

ENTRYPOINT []
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8010"]
