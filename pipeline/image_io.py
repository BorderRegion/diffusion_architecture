from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def write_grayscale_png(path: str | Path, image: np.ndarray) -> None:
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D grayscale image, got {arr.shape}")
    height, width = (int(v) for v in arr.shape)
    raw = b"".join(b"\x00" + arr[row].tobytes() for row in range(height))
    payload = (
        PNG_SIGNATURE
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(raw, level=9))
        + _chunk(b"IEND", b"")
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def scale_nearest(image: np.ndarray, scale: int) -> np.ndarray:
    arr = np.asarray(image, dtype=np.uint8)
    if int(scale) <= 1:
        return arr
    return np.repeat(np.repeat(arr, int(scale), axis=0), int(scale), axis=1)


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
