"""Runtime configuration for the GPU decode worker pool."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_WORKERS_PER_GPU = 2
DEFAULT_QUEUE_CAPACITY_PER_GPU = 64
DEFAULT_JPEG_QUALITY = 90
DEFAULT_DECODER_CACHE_SIZE = 4
DEFAULT_STARTUP_TIMEOUT_SECONDS = 30.0
DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 30.0


class DecoderConfigurationError(ValueError):
    """Raised when the service cannot resolve a usable GPU configuration."""


def _read_positive_integer(variable_name: str, default_value: int) -> int:
    raw_value = os.environ.get(variable_name)
    if raw_value is None:
        return default_value
    try:
        parsed_value = int(raw_value)
    except ValueError as parse_error:
        raise DecoderConfigurationError(
            f"{variable_name} must be a positive integer, got {raw_value!r}"
        ) from parse_error
    if parsed_value <= 0:
        raise DecoderConfigurationError(
            f"{variable_name} must be a positive integer, got {parsed_value}"
        )
    return parsed_value


def _read_positive_float(variable_name: str, default_value: float) -> float:
    raw_value = os.environ.get(variable_name)
    if raw_value is None:
        return default_value
    try:
        parsed_value = float(raw_value)
    except ValueError as parse_error:
        raise DecoderConfigurationError(
            f"{variable_name} must be a positive number, got {raw_value!r}"
        ) from parse_error
    if parsed_value <= 0:
        raise DecoderConfigurationError(
            f"{variable_name} must be a positive number, got {parsed_value}"
        )
    return parsed_value


def _detect_visible_gpu_count() -> int:
    explicit_count = os.environ.get("GPU_DECODE_GPU_COUNT")
    if explicit_count is not None:
        return _read_positive_integer("GPU_DECODE_GPU_COUNT", 1)

    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_devices and visible_devices.strip().lower() not in {"all", "none", "void", "-1"}:
        device_tokens = [token.strip() for token in visible_devices.split(",") if token.strip()]
        if device_tokens:
            return len(device_tokens)

    nvidia_smi_executable = shutil.which("nvidia-smi")
    if nvidia_smi_executable is None:
        raise DecoderConfigurationError(
            "could not find nvidia-smi; set GPU_DECODE_GPU_COUNT explicitly"
        )
    absolute_nvidia_smi_executable = str(Path(nvidia_smi_executable).resolve())

    try:
        gpu_query = subprocess.run(  # noqa: S603 -- executable is resolved via shutil.which.
            [absolute_nvidia_smi_executable, "--query-gpu=index", "--format=csv,noheader"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as query_error:
        raise DecoderConfigurationError(
            "could not detect NVIDIA GPUs; set GPU_DECODE_GPU_COUNT explicitly"
        ) from query_error

    gpu_indices = [line for line in gpu_query.stdout.splitlines() if line.strip()]
    if gpu_query.returncode != 0 or not gpu_indices:
        detail = gpu_query.stderr.strip() or "nvidia-smi returned no GPUs"
        raise DecoderConfigurationError(
            f"could not detect NVIDIA GPUs ({detail}); set GPU_DECODE_GPU_COUNT explicitly"
        )
    return len(gpu_indices)


@dataclass(frozen=True)
class DecoderServiceConfig:
    """Fully resolved settings for the persistent decoder pool."""

    gpu_count: int
    workers_per_gpu: int = DEFAULT_WORKERS_PER_GPU
    queue_capacity_per_gpu: int = DEFAULT_QUEUE_CAPACITY_PER_GPU
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    decoder_cache_size: int = DEFAULT_DECODER_CACHE_SIZE
    startup_timeout_seconds: float = DEFAULT_STARTUP_TIMEOUT_SECONDS
    shutdown_timeout_seconds: float = DEFAULT_SHUTDOWN_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        positive_fields = {
            "gpu_count": self.gpu_count,
            "workers_per_gpu": self.workers_per_gpu,
            "queue_capacity_per_gpu": self.queue_capacity_per_gpu,
            "decoder_cache_size": self.decoder_cache_size,
        }
        for field_name, field_value in positive_fields.items():
            if field_value <= 0:
                raise DecoderConfigurationError(f"{field_name} must be positive")
        if not 1 <= self.jpeg_quality <= 100:
            raise DecoderConfigurationError("jpeg_quality must be between 1 and 100")
        if self.startup_timeout_seconds <= 0:
            raise DecoderConfigurationError("startup_timeout_seconds must be positive")
        if self.shutdown_timeout_seconds <= 0:
            raise DecoderConfigurationError("shutdown_timeout_seconds must be positive")

    @property
    def worker_count(self) -> int:
        return self.gpu_count * self.workers_per_gpu

    @classmethod
    def from_environment(cls) -> DecoderServiceConfig:
        return cls(
            gpu_count=_detect_visible_gpu_count(),
            workers_per_gpu=_read_positive_integer(
                "GPU_DECODE_WORKERS_PER_GPU", DEFAULT_WORKERS_PER_GPU
            ),
            queue_capacity_per_gpu=_read_positive_integer(
                "GPU_DECODE_QUEUE_CAPACITY_PER_GPU", DEFAULT_QUEUE_CAPACITY_PER_GPU
            ),
            jpeg_quality=_read_positive_integer("GPU_DECODE_JPEG_QUALITY", DEFAULT_JPEG_QUALITY),
            decoder_cache_size=_read_positive_integer(
                "GPU_DECODE_DECODER_CACHE_SIZE", DEFAULT_DECODER_CACHE_SIZE
            ),
            startup_timeout_seconds=_read_positive_float(
                "GPU_DECODE_STARTUP_TIMEOUT_SECONDS", DEFAULT_STARTUP_TIMEOUT_SECONDS
            ),
            shutdown_timeout_seconds=_read_positive_float(
                "GPU_DECODE_SHUTDOWN_TIMEOUT_SECONDS", DEFAULT_SHUTDOWN_TIMEOUT_SECONDS
            ),
        )
