from __future__ import annotations

import gzip
import io
import struct
from pathlib import Path
from typing import Any, BinaryIO


TAG_END = 0
TAG_BYTE = 1
TAG_SHORT = 2
TAG_INT = 3
TAG_BYTE_ARRAY = 7
TAG_STRING = 8
TAG_COMPOUND = 10
TAG_INT_ARRAY = 11


def encode_gzip_nbt(root: dict[str, Any], root_name: str = "Schematic") -> bytes:
    raw = io.BytesIO()
    raw.write(bytes([TAG_COMPOUND]))
    _write_string(raw, root_name)
    _write_compound_payload(raw, root)

    compressed = io.BytesIO()
    with gzip.GzipFile(fileobj=compressed, mode="wb", mtime=0) as fh:
        fh.write(raw.getvalue())
    return compressed.getvalue()


def write_gzip_nbt(path: str | Path, root: dict[str, Any], root_name: str = "Schematic") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_gzip_nbt(root, root_name=root_name))


def _write_compound_payload(fh: BinaryIO, value: dict[str, Any]) -> None:
    for key, item in value.items():
        _write_named_tag(fh, str(key), item)
    fh.write(bytes([TAG_END]))


def _write_named_tag(fh: BinaryIO, name: str, value: Any) -> None:
    tag = _tag_for_value(name, value)
    fh.write(bytes([tag]))
    _write_string(fh, name)
    _write_payload(fh, tag, value)


def _tag_for_value(name: str, value: Any) -> int:
    if isinstance(value, dict):
        return TAG_COMPOUND
    if isinstance(value, (bytes, bytearray)):
        return TAG_BYTE_ARRAY
    if isinstance(value, str):
        return TAG_STRING
    if isinstance(value, bool):
        return TAG_BYTE
    if isinstance(value, int):
        if name in {"Width", "Height", "Length"} and -(2**15) <= value < 2**15:
            return TAG_SHORT
        return TAG_INT
    if isinstance(value, (list, tuple)) and all(isinstance(item, int) for item in value):
        return TAG_INT_ARRAY
    raise TypeError(f"unsupported NBT value for {name!r}: {type(value).__name__}")


def _write_payload(fh: BinaryIO, tag: int, value: Any) -> None:
    if tag == TAG_BYTE:
        fh.write(struct.pack(">b", int(value)))
    elif tag == TAG_SHORT:
        fh.write(struct.pack(">h", int(value)))
    elif tag == TAG_INT:
        fh.write(struct.pack(">i", int(value)))
    elif tag == TAG_BYTE_ARRAY:
        data = bytes(value)
        fh.write(struct.pack(">i", len(data)))
        fh.write(data)
    elif tag == TAG_STRING:
        _write_string(fh, str(value))
    elif tag == TAG_COMPOUND:
        _write_compound_payload(fh, value)
    elif tag == TAG_INT_ARRAY:
        items = [int(item) for item in value]
        fh.write(struct.pack(">i", len(items)))
        for item in items:
            fh.write(struct.pack(">i", item))
    else:
        raise TypeError(f"unsupported NBT tag: {tag}")


def _write_string(fh: BinaryIO, value: str) -> None:
    raw = value.encode("utf-8")
    if len(raw) > 65535:
        raise ValueError("NBT string is too long")
    fh.write(struct.pack(">H", len(raw)))
    fh.write(raw)
