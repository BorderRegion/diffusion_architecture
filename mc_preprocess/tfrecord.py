from __future__ import annotations

import struct
from pathlib import Path
from typing import Iterator, Tuple


def iter_tfrecord(path: str | Path) -> Iterator[Tuple[int, bytes]]:
    """Yield `(record_index, payload)` pairs from a TFRecord file.

    TFRecord stores a uint64 little-endian length, masked CRC fields, then the
    payload. CRC validation is intentionally skipped here; the downloader already
    validates file sizes and this keeps the reader dependency-free.
    """

    with open(path, "rb") as fh:
        index = 0
        while True:
            header = fh.read(12)
            if not header:
                return
            if len(header) != 12:
                raise ValueError(f"short TFRecord header in {path}: {len(header)} bytes")
            length = struct.unpack("<Q", header[:8])[0]
            payload = fh.read(length)
            data_crc = fh.read(4)
            if len(payload) != length or len(data_crc) != 4:
                raise ValueError(
                    f"short TFRecord payload in {path}: expected {length}, "
                    f"got payload={len(payload)} crc={len(data_crc)}"
                )
            yield index, payload
            index += 1
