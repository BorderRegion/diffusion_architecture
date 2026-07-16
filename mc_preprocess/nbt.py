from __future__ import annotations

import gzip
import io
import struct
from dataclasses import dataclass
from typing import Any, BinaryIO


class NBTError(ValueError):
    pass


@dataclass
class NBTFile:
    root_name: str
    root: dict[str, Any]


class NBTReader:
    def __init__(self, data: bytes):
        self._fh: BinaryIO = io.BytesIO(data)

    def read_file(self) -> NBTFile:
        tag_type = self._read_u8()
        if tag_type != 10:
            raise NBTError(f"root tag is {tag_type}, expected compound")
        name = self._read_string()
        value = self._read_compound_payload()
        return NBTFile(name, value)

    def _read_exact(self, n: int) -> bytes:
        data = self._fh.read(n)
        if len(data) != n:
            raise NBTError(f"unexpected EOF: wanted {n}, got {len(data)}")
        return data

    def _read_u8(self) -> int:
        data = self._read_exact(1)
        return data[0]

    def _read_i8(self) -> int:
        return struct.unpack(">b", self._read_exact(1))[0]

    def _read_i16(self) -> int:
        return struct.unpack(">h", self._read_exact(2))[0]

    def _read_i32(self) -> int:
        return struct.unpack(">i", self._read_exact(4))[0]

    def _read_i64(self) -> int:
        return struct.unpack(">q", self._read_exact(8))[0]

    def _read_f32(self) -> float:
        return struct.unpack(">f", self._read_exact(4))[0]

    def _read_f64(self) -> float:
        return struct.unpack(">d", self._read_exact(8))[0]

    def _read_string(self) -> str:
        length = struct.unpack(">H", self._read_exact(2))[0]
        return self._read_exact(length).decode("utf-8", errors="replace")

    def _read_payload(self, tag_type: int) -> Any:
        if tag_type == 1:
            return self._read_i8()
        if tag_type == 2:
            return self._read_i16()
        if tag_type == 3:
            return self._read_i32()
        if tag_type == 4:
            return self._read_i64()
        if tag_type == 5:
            return self._read_f32()
        if tag_type == 6:
            return self._read_f64()
        if tag_type == 7:
            length = self._read_i32()
            if length < 0:
                raise NBTError(f"negative byte array length: {length}")
            return self._read_exact(length)
        if tag_type == 8:
            return self._read_string()
        if tag_type == 9:
            child_type = self._read_u8()
            length = self._read_i32()
            if length < 0:
                raise NBTError(f"negative list length: {length}")
            return [self._read_payload(child_type) for _ in range(length)]
        if tag_type == 10:
            return self._read_compound_payload()
        if tag_type == 11:
            length = self._read_i32()
            if length < 0:
                raise NBTError(f"negative int array length: {length}")
            return list(struct.unpack(f">{length}i", self._read_exact(length * 4)))
        if tag_type == 12:
            length = self._read_i32()
            if length < 0:
                raise NBTError(f"negative long array length: {length}")
            return list(struct.unpack(f">{length}q", self._read_exact(length * 8)))
        raise NBTError(f"unsupported tag type: {tag_type}")

    def _read_compound_payload(self) -> dict[str, Any]:
        value: dict[str, Any] = {}
        while True:
            tag_type = self._read_u8()
            if tag_type == 0:
                return value
            name = self._read_string()
            value[name] = self._read_payload(tag_type)


def decode_gzip_nbt(payload: bytes) -> NBTFile:
    """Decode a gzip-compressed NBT file, with raw-NBT fallback."""

    try:
        raw = gzip.decompress(payload)
    except OSError as exc:
        if payload[:1] == b"\x0a":
            raw = payload
        else:
            raise NBTError(f"not gzip or raw NBT: {exc}") from exc
    return NBTReader(raw).read_file()
