"""Versioned lossless binary response format for decoded JPEG batches."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

# COORDINATE: crates/index-ingest/src/gpu_decode.rs owns the Rust peer.
DECODED_CLIP_MAGIC = b"SQD1"
DECODED_CLIP_CONTENT_TYPE = "application/vnd.pareto.decoded-clip"


@dataclass(frozen=True)
class BinaryEncodedFrame:
    timestamp_seconds: float
    jpeg: bytes


def encode_decoded_clip(
    regular_frames: Sequence[BinaryEncodedFrame], last_frame: BinaryEncodedFrame
) -> bytes:
    response_body = bytearray(DECODED_CLIP_MAGIC)
    response_body.extend(struct.pack("<I", len(regular_frames)))
    for frame in (*regular_frames, last_frame):
        response_body.extend(struct.pack("<dI", frame.timestamp_seconds, len(frame.jpeg)))
        response_body.extend(frame.jpeg)
    return bytes(response_body)
