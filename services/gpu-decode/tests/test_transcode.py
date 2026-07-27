"""Behavior tests for EOF-clamped aligned transcoding of truncated video tails."""

from __future__ import annotations

import contextlib
import logging
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.transcode import (
    AlignedTranscodeCommand,
    VideoTranscodeFailure,
    iter_eof_clamped_decode_batches,
    transcode_aligned_video,
)

FRAME_WIDTH = 4
FRAME_HEIGHT = 4


class TruncatedTailDecoder:
    """NVDEC stand-in whose decodable frames stop before the metadata count.

    PyNvVideoCodec 2.1.0 surfaces a truncated tail either as a short batch or
    as an ``IndexError: list index out of range``; ``raise_index_error_past_tail``
    selects which manifestation to model.
    """

    def __init__(
        self,
        *,
        metadata_frame_count: int,
        decodable_frame_count: int,
        raise_index_error_past_tail: bool = False,
    ) -> None:
        self.metadata_frame_count = metadata_frame_count
        self.decodable_frame_count = decodable_frame_count
        self.raise_index_error_past_tail = raise_index_error_past_tail
        self.seeked_indices: list[int] = []
        self.requested_batches: list[list[int]] = []

    def __len__(self) -> int:
        return self.metadata_frame_count

    def seek_to_index(self, frame_index: int) -> None:
        self.seeked_indices.append(frame_index)

    def get_batch_frames_by_index(self, frame_indices: list[int]) -> list[Any]:
        self.requested_batches.append(list(frame_indices))
        if self.raise_index_error_past_tail and any(
            frame_index >= self.decodable_frame_count for frame_index in frame_indices
        ):
            raise IndexError("list index out of range")
        return [
            np.full((3, FRAME_HEIGHT, FRAME_WIDTH), frame_index % 256, dtype=np.uint8)
            for frame_index in frame_indices
            if frame_index < self.decodable_frame_count
        ]


class FakeCudaTensor:
    """Numpy-backed stand-in for the torch tensor surface the transcoder uses."""

    def __init__(self, array: Any) -> None:
        self.array = np.asarray(array)

    @property
    def ndim(self) -> int:
        return int(self.array.ndim)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.array.shape)

    @property
    def device(self) -> str:
        return "fake-cuda"

    def stride(self) -> tuple[int, ...]:
        return tuple(stride // self.array.itemsize for stride in self.array.strides)

    def data_ptr(self) -> int:
        return int(self.array.ctypes.data)

    def permute(self, *dimension_order: int) -> FakeCudaTensor:
        return FakeCudaTensor(np.transpose(self.array, dimension_order))

    def unbind(self) -> list[FakeCudaTensor]:
        return [FakeCudaTensor(frame) for frame in self.array]

    def __setitem__(self, key: Any, value: Any) -> None:
        self.array[key] = value.array if isinstance(value, FakeCudaTensor) else value


class FakeCudaStream:
    def __init__(self) -> None:
        self.cuda_stream = 0

    def synchronize(self) -> None:
        return None


class RecordingEncoder:
    """NVENC stand-in recording the source-frame fill value of every encode."""

    def __init__(self) -> None:
        self.encoded_fill_values: list[int] = []

    def Encode(self, packed_frame: Any) -> bytes:
        packed_tensor = packed_frame._packed_tensor
        self.encoded_fill_values.append(int(packed_tensor.array[0, 0, 0]))
        return b"chunk"

    def EndEncode(self) -> bytes:
        return b"end"


@dataclass
class FakeGpuEnvironment:
    encoder: RecordingEncoder
    decoder: TruncatedTailDecoder | None = None
    simple_decoder_calls: list[dict[str, Any]] = field(default_factory=list)


@pytest.fixture
def fake_gpu_environment(monkeypatch: pytest.MonkeyPatch) -> FakeGpuEnvironment:
    """Install numpy-backed torch and PyNvVideoCodec stand-ins for import."""
    environment = FakeGpuEnvironment(encoder=RecordingEncoder())

    def create_simple_decoder(video_path: str, **decoder_options: Any) -> TruncatedTailDecoder:
        environment.simple_decoder_calls.append({"video_path": video_path, **decoder_options})
        assert environment.decoder is not None, "test must assign fake_gpu_environment.decoder"
        return environment.decoder

    def create_encoder(*encoder_args: Any, **encoder_options: Any) -> RecordingEncoder:
        return environment.encoder

    fake_nvcodec: Any = types.ModuleType("PyNvVideoCodec")
    fake_nvcodec.OutputColorType = types.SimpleNamespace(RGBP="RGBP")
    fake_nvcodec.SimpleDecoder = create_simple_decoder
    fake_nvcodec.CreateEncoder = create_encoder

    def stack_tensors(tensors: list[FakeCudaTensor]) -> FakeCudaTensor:
        return FakeCudaTensor(np.stack([tensor.array for tensor in tensors]))

    def wrap_dlpack_frame(decoded_frame: Any) -> FakeCudaTensor:
        return FakeCudaTensor(decoded_frame)

    def empty_tensor(
        shape: tuple[int, ...], dtype: Any = None, device: Any = None
    ) -> FakeCudaTensor:
        return FakeCudaTensor(np.empty(shape, dtype=np.uint8))

    def open_cuda_stream(cuda_stream: Any) -> contextlib.AbstractContextManager[None]:
        return contextlib.nullcontext()

    fake_torch: Any = types.ModuleType("torch")
    fake_torch.uint8 = np.uint8
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        set_device=lambda gpu_id: None,
        Stream=lambda device: FakeCudaStream(),
        stream=open_cuda_stream,
    )
    fake_torch.stack = stack_tensors
    fake_torch.from_dlpack = wrap_dlpack_frame
    fake_torch.empty = empty_tensor

    monkeypatch.setitem(sys.modules, "PyNvVideoCodec", fake_nvcodec)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", types.ModuleType("torch.nn"))
    monkeypatch.setitem(sys.modules, "torch.nn.functional", types.ModuleType("torch.nn.functional"))
    return environment


def _aligned_transcode_command(
    tmp_path: Path, source_frame_indices: tuple[int, ...]
) -> AlignedTranscodeCommand:
    return AlignedTranscodeCommand(
        video_path=str(tmp_path / "input.mp4"),
        output_annex_b_path=str(tmp_path / "aligned.h264"),
        source_frame_indices=source_frame_indices,
        target_width=FRAME_WIDTH,
        target_height=FRAME_HEIGHT,
        fps=30,
        gpu_id=0,
        batch_size=4,
    )


def test_truncated_tail_short_read_clamps_succeeds_and_logs(
    tmp_path: Path,
    fake_gpu_environment: FakeGpuEnvironment,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_gpu_environment.decoder = TruncatedTailDecoder(
        metadata_frame_count=10, decodable_frame_count=6
    )
    command = _aligned_transcode_command(tmp_path, tuple(range(10)))

    with caplog.at_level(logging.WARNING, logger="app.transcode"):
        result = transcode_aligned_video(command)

    assert fake_gpu_environment.encoder.encoded_fill_values == [0, 1, 2, 3, 4, 5, 5, 5, 5, 5]
    assert fake_gpu_environment.decoder.requested_batches == [[0, 1, 2, 3], [4, 5, 6, 7], [5]]
    assert result.output_frame_count == 10
    assert result.unique_source_frame_count == 10
    assert Path(result.output_annex_b_path).read_bytes() == b"chunk" * 10 + b"end"
    assert not Path(f"{result.output_annex_b_path}.partial").exists()
    assert "clamping 4 of 10 requested output frames" in caplog.text


def test_truncated_tail_index_error_clamps_to_last_decoded_frame(
    tmp_path: Path,
    fake_gpu_environment: FakeGpuEnvironment,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_gpu_environment.decoder = TruncatedTailDecoder(
        metadata_frame_count=10, decodable_frame_count=6, raise_index_error_past_tail=True
    )
    command = _aligned_transcode_command(tmp_path, tuple(range(10)))

    with caplog.at_level(logging.WARNING, logger="app.transcode"):
        result = transcode_aligned_video(command)

    # The whole [4, 5, 6, 7] batch raises, so the clamp falls back to the last
    # frame the previous batch delivered rather than failing the episode.
    assert fake_gpu_environment.encoder.encoded_fill_values == [0, 1, 2, 3, 3, 3, 3, 3, 3, 3]
    assert fake_gpu_environment.decoder.requested_batches == [[0, 1, 2, 3], [4, 5, 6, 7], [3], [3]]
    assert result.output_frame_count == 10
    assert Path(result.output_annex_b_path).read_bytes() == b"chunk" * 10 + b"end"
    assert "clamping 6 of 10 requested output frames" in caplog.text


def test_video_that_decodes_to_zero_frames_fails_loudly(
    tmp_path: Path, fake_gpu_environment: FakeGpuEnvironment
) -> None:
    fake_gpu_environment.decoder = TruncatedTailDecoder(
        metadata_frame_count=10, decodable_frame_count=0
    )
    command = _aligned_transcode_command(tmp_path, tuple(range(10)))

    with pytest.raises(VideoTranscodeFailure, match="no decodable frames"):
        transcode_aligned_video(command)

    assert not Path(command.output_annex_b_path).exists()
    assert not Path(f"{command.output_annex_b_path}.partial").exists()


def test_index_error_with_no_prior_decoded_frames_fails_loudly() -> None:
    decoder = TruncatedTailDecoder(
        metadata_frame_count=4, decodable_frame_count=0, raise_index_error_past_tail=True
    )

    with pytest.raises(VideoTranscodeFailure, match="no decodable frames"):
        list(iter_eof_clamped_decode_batches(decoder, (0, 1, 2, 3), 4, "episode.mp4"))


def test_truncation_on_batch_boundary_redecodes_the_final_frame() -> None:
    decoder = TruncatedTailDecoder(metadata_frame_count=8, decodable_frame_count=4)

    batches = list(iter_eof_clamped_decode_batches(decoder, tuple(range(8)), 4, "episode.mp4"))

    assert [batch_indices for batch_indices, _, _ in batches] == [(0, 1, 2, 3), (3, 3, 3, 3)]
    assert batches[1][1] == (3,)
    assert [int(frame[0, 0, 0]) for frame in batches[1][2]] == [3]
    assert decoder.requested_batches == [[0, 1, 2, 3], [4, 5, 6, 7], [3]]


def test_full_length_video_decodes_without_clamping(
    caplog: pytest.LogCaptureFixture,
) -> None:
    decoder = TruncatedTailDecoder(metadata_frame_count=8, decodable_frame_count=8)

    with caplog.at_level(logging.WARNING, logger="app.transcode"):
        batches = list(iter_eof_clamped_decode_batches(decoder, (0, 2, 2, 5, 7), 4, "episode.mp4"))

    assert [batch_indices for batch_indices, _, _ in batches] == [(0, 2, 2, 5), (7,)]
    assert [unique_indices for _, unique_indices, _ in batches] == [(0, 2, 5), (7,)]
    assert [
        [int(frame[0, 0, 0]) for frame in decoded_frames] for _, _, decoded_frames in batches
    ] == [[0, 2, 5], [7]]
    assert not caplog.records
