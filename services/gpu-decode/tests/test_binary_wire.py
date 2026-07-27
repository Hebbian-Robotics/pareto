from __future__ import annotations

import struct

from app.binary_wire import (
    DECODED_CLIP_MAGIC,
    BinaryEncodedFrame,
    encode_decoded_clip,
)


def test_decoded_clip_preserves_timestamps_and_jpeg_bytes() -> None:
    regular_frame = BinaryEncodedFrame(12.5, b"\xff\xd8regular\xff\xd9")
    last_frame = BinaryEncodedFrame(0.75, b"\xff\xd8last\x00\xff\xd9")

    response_body = encode_decoded_clip([regular_frame], last_frame)

    assert response_body[:4] == DECODED_CLIP_MAGIC
    assert struct.unpack_from("<I", response_body, 4) == (1,)
    cursor = 8
    for expected_frame in (regular_frame, last_frame):
        timestamp_seconds, jpeg_size = struct.unpack_from("<dI", response_body, cursor)
        cursor += 12
        assert timestamp_seconds == expected_frame.timestamp_seconds
        assert response_body[cursor : cursor + jpeg_size] == expected_frame.jpeg
        cursor += jpeg_size
    assert cursor == len(response_body)
