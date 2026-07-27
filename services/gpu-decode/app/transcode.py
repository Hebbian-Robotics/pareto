"""Device-resident indexed NVDEC, CUDA resize, and NVENC transcoding."""

from __future__ import annotations

import importlib
import logging
import os
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_ALIGNED_OUTPUT_FRAMES = 100_000
MAX_TRANSCODE_BATCH_SIZE = 256

logger = logging.getLogger(__name__)


class InvalidTranscodeRequest(ValueError):
    """A caller-supplied aligned transcode request violates the contract."""


class VideoTranscodeFailure(RuntimeError):
    """The device-resident decode, resize, or encode pipeline failed."""


class TransientVideoTranscodeFailure(VideoTranscodeFailure):
    """A temporary GPU or encoder-session failure may succeed on retry."""


@dataclass(frozen=True)
class AlignedTranscodeCommand:
    """One source video and the exact source-frame sequence to encode."""

    video_path: str
    output_annex_b_path: str
    source_frame_indices: tuple[int, ...]
    target_width: int
    target_height: int
    fps: int
    gpu_id: int
    constant_quality: int = 23
    preset: str = "P1"
    batch_size: int = 64


@dataclass(frozen=True)
class AlignedTranscodeResult:
    """Measured outcome returned after the atomic elementary stream is durable."""

    output_annex_b_path: str
    output_frame_count: int
    unique_source_frame_count: int
    encoded_bytes: int
    wall_time_seconds: float


def validate_aligned_transcode_command(
    command: AlignedTranscodeCommand, allowed_output_root: Path
) -> None:
    """Validate source, output confinement, alignment, and encoder limits."""
    try:
        source_path = Path(command.video_path).resolve(strict=True)
    except OSError as path_error:
        raise InvalidTranscodeRequest(
            f"video_path is not a readable file: {path_error}"
        ) from path_error
    if not source_path.is_file():
        raise InvalidTranscodeRequest(f"video_path is not a readable file: {source_path}")

    try:
        resolved_output_root = allowed_output_root.resolve(strict=True)
    except OSError as path_error:
        raise InvalidTranscodeRequest(
            f"configured transcode output root is not readable: {path_error}"
        ) from path_error
    if not resolved_output_root.is_dir():
        raise InvalidTranscodeRequest(
            f"configured transcode output root is not a directory: {resolved_output_root}"
        )

    output_path = Path(command.output_annex_b_path)
    if output_path.suffix != ".h264":
        raise InvalidTranscodeRequest("output_annex_b_path must end in .h264")
    try:
        resolved_output_path = output_path.resolve(strict=False)
        resolved_output_path.relative_to(resolved_output_root)
    except (OSError, ValueError) as path_error:
        raise InvalidTranscodeRequest(
            f"output_annex_b_path must be inside {resolved_output_root}"
        ) from path_error
    if resolved_output_path == source_path:
        raise InvalidTranscodeRequest("output_annex_b_path must differ from video_path")
    if resolved_output_path.exists():
        raise InvalidTranscodeRequest(f"output file already exists: {resolved_output_path}")
    if not resolved_output_path.parent.is_dir():
        raise InvalidTranscodeRequest(
            f"output parent directory does not exist: {resolved_output_path.parent}"
        )

    frame_count = len(command.source_frame_indices)
    if frame_count == 0:
        raise InvalidTranscodeRequest("source_frame_indices must not be empty")
    if frame_count > MAX_ALIGNED_OUTPUT_FRAMES:
        raise InvalidTranscodeRequest(
            f"source_frame_indices contains {frame_count} frames; "
            f"maximum is {MAX_ALIGNED_OUTPUT_FRAMES}"
        )
    if command.source_frame_indices[0] < 0:
        raise InvalidTranscodeRequest("source_frame_indices must be non-negative")
    if any(
        current_index < previous_index
        for previous_index, current_index in zip(
            command.source_frame_indices, command.source_frame_indices[1:], strict=False
        )
    ):
        raise InvalidTranscodeRequest("source_frame_indices must be non-decreasing")

    if command.target_width < 2 or command.target_width % 2 != 0:
        raise InvalidTranscodeRequest("target_width must be an even integer of at least 2")
    if command.target_height < 2 or command.target_height % 2 != 0:
        raise InvalidTranscodeRequest("target_height must be an even integer of at least 2")
    if not 1 <= command.fps <= 240:
        raise InvalidTranscodeRequest("fps must be between 1 and 240")
    if command.gpu_id < 0:
        raise InvalidTranscodeRequest("gpu_id must be non-negative")
    if not 0 <= command.constant_quality <= 51:
        raise InvalidTranscodeRequest("constant_quality must be between 0 and 51")
    if not command.preset.strip():
        raise InvalidTranscodeRequest("preset must not be empty")
    if not 1 <= command.batch_size <= MAX_TRANSCODE_BATCH_SIZE:
        raise InvalidTranscodeRequest(
            f"batch_size must be between 1 and {MAX_TRANSCODE_BATCH_SIZE}"
        )


class _CudaPackedFrame:
    """Keep a packed CUDA tensor alive and expose its memory to NVENC."""

    def __init__(self, packed_tensor: Any, cuda_stream_pointer: int) -> None:
        self._packed_tensor = packed_tensor
        self.__cuda_array_interface__ = {
            "shape": tuple(int(dimension) for dimension in packed_tensor.shape),
            "strides": tuple(int(stride) for stride in packed_tensor.stride()),
            "typestr": "|u1",
            "data": (int(packed_tensor.data_ptr()), False),
            "version": 3,
            "stream": cuda_stream_pointer,
        }

    def cuda(self) -> _CudaPackedFrame:
        """Expose this packed single-plane surface to PyNvVideoCodec."""
        return self


def iter_eof_clamped_decode_batches(
    decoder: Any,
    source_frame_indices: Sequence[int],
    batch_size: int,
    video_path: str,
) -> Iterator[tuple[tuple[int, ...], tuple[int, ...], list[Any]]]:
    """Decode per-batch NVDEC frames, clamping requests past a truncated tail.

    Container metadata counts packets, but NVDEC can legitimately decode fewer
    frames from a short or truncated video tail: past the last decodable frame
    PyNvVideoCodec 2.1.0 either returns a short batch or raises ``IndexError:
    list index out of range``. Matching the sampling path's established
    short-read semantics (see ``app.decoder.frame_index_from_time_with_eof_clamp``),
    requested indices beyond the last decoded frame clamp to the final
    decodable frame. A video that decodes to ZERO frames still fails loudly;
    per-episode quarantine upstream owns that case.

    Yields one ``(batch_indices, unique_batch_indices, decoded_frames)`` tuple
    per batch, where ``decoded_frames`` aligns one-to-one with
    ``unique_batch_indices`` and every batch index is present in
    ``unique_batch_indices``.
    """
    last_decodable_frame_index: int | None = None
    highest_decoded_frame_index: int | None = None
    for batch_start in range(0, len(source_frame_indices), batch_size):
        batch_indices = tuple(source_frame_indices[batch_start : batch_start + batch_size])
        if last_decodable_frame_index is not None:
            batch_indices = tuple(
                min(frame_index, last_decodable_frame_index) for frame_index in batch_indices
            )
        unique_batch_indices = tuple(dict.fromkeys(batch_indices))
        try:
            decoder.seek_to_index(unique_batch_indices[0])
            decoded_frames = list(decoder.get_batch_frames_by_index(list(unique_batch_indices)))
        except IndexError:
            # PyNvVideoCodec raises `list index out of range` instead of
            # returning a short batch when an indexed request reaches past the
            # decodable end of the video. Model it as an all-frames-short read.
            decoded_frames = []
        if len(decoded_frames) > len(unique_batch_indices):
            raise VideoTranscodeFailure(
                f"NVDEC returned {len(decoded_frames)} frames for "
                f"{len(unique_batch_indices)} unique source indices"
            )
        if len(decoded_frames) < len(unique_batch_indices):
            if decoded_frames:
                # NVDEC delivers requested indices in ascending order, so a
                # short batch is a prefix: its last frame marks the true tail.
                last_decodable_frame_index = unique_batch_indices[len(decoded_frames) - 1]
                unique_batch_indices = unique_batch_indices[: len(decoded_frames)]
            elif highest_decoded_frame_index is None:
                raise VideoTranscodeFailure(
                    f"NVDEC decoded zero frames from {video_path}; "
                    "the video has no decodable frames"
                )
            else:
                # The truncation boundary landed exactly on a batch boundary:
                # every index in this batch sits past the tail. Re-decode the
                # final decodable frame so this batch can reuse it.
                last_decodable_frame_index = highest_decoded_frame_index
                unique_batch_indices = (last_decodable_frame_index,)
                decoder.seek_to_index(last_decodable_frame_index)
                decoded_frames = list(
                    decoder.get_batch_frames_by_index([last_decodable_frame_index])
                )
                if len(decoded_frames) != 1:
                    raise VideoTranscodeFailure(
                        f"NVDEC could not re-decode previously decodable frame "
                        f"{last_decodable_frame_index} of {video_path}"
                    )
            batch_indices = tuple(
                min(frame_index, last_decodable_frame_index) for frame_index in batch_indices
            )
            clamped_request_count = sum(
                1
                for frame_index in source_frame_indices
                if frame_index > last_decodable_frame_index
            )
            logger.warning(
                "NVDEC delivered no frames past source index %d of %s; clamping %d of %d "
                "requested output frames to the final decodable frame",
                last_decodable_frame_index,
                video_path,
                clamped_request_count,
                len(source_frame_indices),
            )
        highest_decoded_frame_index = unique_batch_indices[-1]
        yield batch_indices, unique_batch_indices, decoded_frames


def transcode_aligned_video(command: AlignedTranscodeCommand) -> AlignedTranscodeResult:
    """Run exact indexed frame selection without moving decoded pixels to host."""
    started_at = time.perf_counter()
    partial_output_path = Path(f"{command.output_annex_b_path}.partial")
    output_path = Path(command.output_annex_b_path)
    partial_output_path.unlink(missing_ok=True)

    try:
        nvcodec_module: Any = importlib.import_module("PyNvVideoCodec")
        torch_module: Any = importlib.import_module("torch")
        torch_functional_module: Any = importlib.import_module("torch.nn.functional")
        if not bool(torch_module.cuda.is_available()):
            raise VideoTranscodeFailure("PyTorch reports that CUDA is unavailable")
        torch_module.cuda.set_device(command.gpu_id)
        encoder_input_stream = torch_module.cuda.Stream(device=command.gpu_id)

        decoder = nvcodec_module.SimpleDecoder(
            command.video_path,
            gpu_id=command.gpu_id,
            use_device_memory=True,
            decoder_cache_size=1,
            output_color_type=nvcodec_module.OutputColorType.RGBP,
        )
        source_frame_count = len(decoder)
        final_requested_index = command.source_frame_indices[-1]
        if final_requested_index >= source_frame_count:
            raise InvalidTranscodeRequest(
                f"source frame index {final_requested_index} exceeds video frame count "
                f"{source_frame_count}"
            )

        encoder = nvcodec_module.CreateEncoder(
            command.target_width,
            command.target_height,
            "ABGR",
            False,
            gpu_id=command.gpu_id,
            codec="h264",
            preset=command.preset,
            fps=command.fps,
            rc="constqp",
            constqp=command.constant_quality,
            bf=0,
            colorspace="bt709",
            repeatspspps=1,
        )

        encoded_byte_count = 0
        with partial_output_path.open("xb") as output_file:
            for (
                batch_indices,
                unique_batch_indices,
                decoded_frames,
            ) in iter_eof_clamped_decode_batches(
                decoder,
                command.source_frame_indices,
                command.batch_size,
                command.video_path,
            ):
                with torch_module.cuda.stream(encoder_input_stream):
                    # Decoder surfaces are borrowed. Stacking gives this batch
                    # owned CUDA storage before a surface can be reused.
                    decoded_rgb_frames = torch_module.stack(
                        [
                            torch_module.from_dlpack(decoded_frame)
                            for decoded_frame in decoded_frames
                        ]
                    )
                    if decoded_rgb_frames.ndim != 4 or decoded_rgb_frames.shape[1] != 3:
                        raise VideoTranscodeFailure(
                            "expected NVDEC RGBP frames shaped [N,3,H,W], got "
                            f"{tuple(decoded_rgb_frames.shape)}"
                        )
                    resized_rgb_frames = decoded_rgb_frames
                    if tuple(decoded_rgb_frames.shape[2:]) != (
                        command.target_height,
                        command.target_width,
                    ):
                        resized_rgb_frames = (
                            torch_functional_module.interpolate(
                                decoded_rgb_frames.float(),
                                size=(command.target_height, command.target_width),
                                mode="bilinear",
                                align_corners=False,
                                antialias=True,
                            )
                            .round()
                            .clamp(0, 255)
                            .to(torch_module.uint8)
                        )

                    # Pack every unique surface as one batched CUDA operation.
                    # Keeping this tensor alive until every Encode call in the
                    # batch also guarantees NVENC cannot observe reused storage.
                    packed_rgba_frames = torch_module.empty(
                        (
                            len(unique_batch_indices),
                            command.target_height,
                            command.target_width,
                            4,
                        ),
                        dtype=torch_module.uint8,
                        device=resized_rgb_frames.device,
                    )
                    packed_rgba_frames[:, :, :, :3] = resized_rgb_frames.permute(0, 2, 3, 1)
                    packed_rgba_frames[:, :, :, 3] = 255

                # PyNvVideoCodec consumes the CUDA Array Interface but does
                # not retain the producer event. Complete the batched pack
                # before handing its views to NVENC.
                encoder_input_stream.synchronize()
                packed_frame_by_source_index = dict(
                    zip(unique_batch_indices, packed_rgba_frames.unbind(), strict=True)
                )
                for source_frame_index in batch_indices:
                    # ABGR is a word-ordered A8B8G8R8 format. On little-endian
                    # CUDA hosts NVENC expects RGBA bytes.
                    encoded_chunk = bytes(
                        encoder.Encode(
                            _CudaPackedFrame(
                                packed_frame_by_source_index[source_frame_index],
                                int(encoder_input_stream.cuda_stream),
                            )
                        )
                    )
                    output_file.write(encoded_chunk)
                    encoded_byte_count += len(encoded_chunk)

            final_encoded_chunk = bytes(encoder.EndEncode())
            output_file.write(final_encoded_chunk)
            encoded_byte_count += len(final_encoded_chunk)
            output_file.flush()
            os.fsync(output_file.fileno())
        partial_output_path.replace(output_path)
    except (InvalidTranscodeRequest, VideoTranscodeFailure):
        partial_output_path.unlink(missing_ok=True)
        raise
    except Exception as transcode_error:
        partial_output_path.unlink(missing_ok=True)
        failure_type = (
            TransientVideoTranscodeFailure
            if _is_transient_encoder_failure(transcode_error)
            else VideoTranscodeFailure
        )
        raise failure_type(
            f"GPU {command.gpu_id} aligned transcode failed: {transcode_error}"
        ) from transcode_error

    return AlignedTranscodeResult(
        output_annex_b_path=str(output_path),
        output_frame_count=len(command.source_frame_indices),
        # Request-derived on purpose: converter clients cross-check this
        # against their alignment plan, which must stay satisfied even when a
        # truncated tail clamps some indices to the final decodable frame.
        unique_source_frame_count=len(set(command.source_frame_indices)),
        encoded_bytes=encoded_byte_count,
        wall_time_seconds=time.perf_counter() - started_at,
    )


def _is_transient_encoder_failure(transcode_error: Exception) -> bool:
    """Identify NVENC resource/session failures that merit a bounded retry."""
    error_message = str(transcode_error)
    transient_failure_markers = (
        "nvEncOpenEncodeSessionEx",
        "NV_ENC_ERR_ENCODER_BUSY",
        "NV_ENC_ERR_OUT_OF_MEMORY",
        "NV_ENC_ERR_RESOURCE_UNAVAILABLE",
        "CUDA-capable device(s) is/are busy or unavailable",
        "cudaErrorDevicesUnavailable",
    )
    return any(marker in error_message for marker in transient_failure_markers)
