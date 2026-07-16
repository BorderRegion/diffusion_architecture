from __future__ import annotations

from pathlib import Path

import numpy as np

from mc_preprocess.nbt_write import write_gzip_nbt
from mc_preprocess.schematic import ParsedStructure, is_air_state, parse_schematic_payload


def encode_varint(value: int) -> bytes:
    value = int(value)
    if value < 0:
        raise ValueError("varint value must be non-negative")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def write_sponge_schematic(
    mask: np.ndarray,
    path: str | Path,
    block_state: str = "minecraft:stone_bricks",
) -> None:
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 3:
        raise ValueError(f"expected 3D mask, got {mask.shape}")
    width, height, length = (int(v) for v in mask.shape)
    if width <= 0 or height <= 0 or length <= 0:
        raise ValueError(f"invalid schematic shape: {mask.shape}")

    flat = np.transpose(mask, (1, 2, 0)).reshape(-1)
    block_data = b"".join(encode_varint(1 if occupied else 0) for occupied in flat.tolist())
    root = {
        "Version": 2,
        "DataVersion": 2975,
        "Width": width,
        "Height": height,
        "Length": length,
        "PaletteMax": 2,
        "Palette": {
            "minecraft:air": 0,
            block_state: 1,
        },
        "BlockData": block_data,
    }
    write_gzip_nbt(path, root, root_name="Schematic")


def parsed_to_occupancy(parsed: ParsedStructure) -> np.ndarray:
    air_ids = {idx for idx, state in enumerate(parsed.palette) if is_air_state(state)}
    flat = np.asarray(parsed.flat_blocks, dtype=np.int32)
    if air_ids:
        occupied_flat = np.ones(flat.shape, dtype=bool)
        for air_id in air_ids:
            occupied_flat &= flat != int(air_id)
    else:
        occupied_flat = np.ones(flat.shape, dtype=bool)
    yzx = occupied_flat.reshape((parsed.height, parsed.length, parsed.width))
    return np.transpose(yzx, (2, 0, 1)).copy()


def read_schematic_occupancy(path: str | Path) -> np.ndarray:
    parsed = parse_schematic_payload(Path(path).read_bytes())
    return parsed_to_occupancy(parsed)
