"""Configuration parsing tests."""

from __future__ import annotations

import pytest

from app.config import DecoderConfigurationError, DecoderServiceConfig


def test_explicit_gpu_count_and_worker_count_are_resolved(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GPU_DECODE_GPU_COUNT", "8")
    monkeypatch.setenv("GPU_DECODE_WORKERS_PER_GPU", "2")

    config = DecoderServiceConfig.from_environment()

    assert config.gpu_count == 8
    assert config.worker_count == 16


def test_lifecycle_timeouts_are_resolved(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GPU_DECODE_GPU_COUNT", "1")
    monkeypatch.setenv("GPU_DECODE_STARTUP_TIMEOUT_SECONDS", "4.5")
    monkeypatch.setenv("GPU_DECODE_SHUTDOWN_TIMEOUT_SECONDS", "2.5")

    config = DecoderServiceConfig.from_environment()

    assert config.startup_timeout_seconds == 4.5
    assert config.shutdown_timeout_seconds == 2.5


def test_invalid_worker_count_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GPU_DECODE_GPU_COUNT", "1")
    monkeypatch.setenv("GPU_DECODE_WORKERS_PER_GPU", "0")

    with pytest.raises(DecoderConfigurationError, match="positive integer"):
        DecoderServiceConfig.from_environment()


def test_jpeg_quality_above_one_hundred_is_rejected() -> None:
    with pytest.raises(DecoderConfigurationError, match="between 1 and 100"):
        DecoderServiceConfig(gpu_count=1, jpeg_quality=101)


def test_non_positive_shutdown_timeout_is_rejected() -> None:
    with pytest.raises(DecoderConfigurationError, match="shutdown_timeout_seconds"):
        DecoderServiceConfig(gpu_count=1, shutdown_timeout_seconds=0.0)
