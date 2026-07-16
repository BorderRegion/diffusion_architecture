from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List

import numpy as np

from .nbt import NBTError, decode_gzip_nbt
from .quality import state_is_placeholder_air


AIR_STATES = {
    "minecraft:air",
    "minecraft:cave_air",
    "minecraft:void_air",
    "legacy:0:0",
    "legacy:0",
}


# Common Java legacy block IDs used by old .schematic files. Root-provided
# mappings still take precedence when available; legacy data values are preserved
# as `[legacy_data=N]`.
LEGACY_ID_TO_NAME = {
    0: "minecraft:air",
    1: "minecraft:stone",
    2: "minecraft:grass_block",
    3: "minecraft:dirt",
    4: "minecraft:cobblestone",
    5: "minecraft:planks",
    6: "minecraft:sapling",
    7: "minecraft:bedrock",
    8: "minecraft:flowing_water",
    9: "minecraft:water",
    10: "minecraft:flowing_lava",
    11: "minecraft:lava",
    12: "minecraft:sand",
    13: "minecraft:gravel",
    14: "minecraft:gold_ore",
    15: "minecraft:iron_ore",
    16: "minecraft:coal_ore",
    17: "minecraft:log",
    18: "minecraft:leaves",
    19: "minecraft:sponge",
    20: "minecraft:glass",
    21: "minecraft:lapis_ore",
    22: "minecraft:lapis_block",
    23: "minecraft:dispenser",
    24: "minecraft:sandstone",
    25: "minecraft:noteblock",
    26: "minecraft:bed",
    27: "minecraft:golden_rail",
    28: "minecraft:detector_rail",
    29: "minecraft:sticky_piston",
    30: "minecraft:web",
    31: "minecraft:tallgrass",
    32: "minecraft:deadbush",
    33: "minecraft:piston",
    35: "minecraft:wool",
    37: "minecraft:yellow_flower",
    38: "minecraft:red_flower",
    39: "minecraft:brown_mushroom",
    40: "minecraft:red_mushroom",
    41: "minecraft:gold_block",
    42: "minecraft:iron_block",
    43: "minecraft:double_stone_slab",
    44: "minecraft:stone_slab",
    45: "minecraft:brick_block",
    46: "minecraft:tnt",
    47: "minecraft:bookshelf",
    48: "minecraft:mossy_cobblestone",
    49: "minecraft:obsidian",
    50: "minecraft:torch",
    51: "minecraft:fire",
    52: "minecraft:mob_spawner",
    53: "minecraft:oak_stairs",
    54: "minecraft:chest",
    55: "minecraft:redstone_wire",
    56: "minecraft:diamond_ore",
    57: "minecraft:diamond_block",
    58: "minecraft:crafting_table",
    59: "minecraft:wheat",
    60: "minecraft:farmland",
    61: "minecraft:furnace",
    62: "minecraft:lit_furnace",
    63: "minecraft:standing_sign",
    64: "minecraft:wooden_door",
    65: "minecraft:ladder",
    66: "minecraft:rail",
    67: "minecraft:stone_stairs",
    68: "minecraft:wall_sign",
    69: "minecraft:lever",
    70: "minecraft:stone_pressure_plate",
    71: "minecraft:iron_door",
    72: "minecraft:wooden_pressure_plate",
    73: "minecraft:redstone_ore",
    74: "minecraft:lit_redstone_ore",
    75: "minecraft:unlit_redstone_torch",
    76: "minecraft:redstone_torch",
    77: "minecraft:stone_button",
    78: "minecraft:snow_layer",
    79: "minecraft:ice",
    80: "minecraft:snow",
    81: "minecraft:cactus",
    82: "minecraft:clay",
    83: "minecraft:reeds",
    84: "minecraft:jukebox",
    85: "minecraft:fence",
    86: "minecraft:pumpkin",
    87: "minecraft:netherrack",
    88: "minecraft:soul_sand",
    89: "minecraft:glowstone",
    90: "minecraft:portal",
    91: "minecraft:lit_pumpkin",
    92: "minecraft:cake",
    93: "minecraft:unpowered_repeater",
    94: "minecraft:powered_repeater",
    95: "minecraft:stained_glass",
    96: "minecraft:trapdoor",
    97: "minecraft:monster_egg",
    98: "minecraft:stonebrick",
    99: "minecraft:brown_mushroom_block",
    100: "minecraft:red_mushroom_block",
    101: "minecraft:iron_bars",
    102: "minecraft:glass_pane",
    103: "minecraft:melon_block",
    106: "minecraft:vine",
    107: "minecraft:fence_gate",
    108: "minecraft:brick_stairs",
    109: "minecraft:stone_brick_stairs",
    110: "minecraft:mycelium",
    111: "minecraft:waterlily",
    112: "minecraft:nether_brick",
    113: "minecraft:nether_brick_fence",
    114: "minecraft:nether_brick_stairs",
    116: "minecraft:enchanting_table",
    117: "minecraft:brewing_stand",
    120: "minecraft:end_portal_frame",
    121: "minecraft:end_stone",
    123: "minecraft:redstone_lamp",
    124: "minecraft:lit_redstone_lamp",
    125: "minecraft:double_wooden_slab",
    126: "minecraft:wooden_slab",
    127: "minecraft:cocoa",
    128: "minecraft:sandstone_stairs",
    129: "minecraft:emerald_ore",
    130: "minecraft:ender_chest",
    131: "minecraft:tripwire_hook",
    132: "minecraft:tripwire",
    133: "minecraft:emerald_block",
    134: "minecraft:spruce_stairs",
    135: "minecraft:birch_stairs",
    136: "minecraft:jungle_stairs",
    137: "minecraft:command_block",
    138: "minecraft:beacon",
    139: "minecraft:cobblestone_wall",
    140: "minecraft:flower_pot",
    143: "minecraft:wooden_button",
    145: "minecraft:anvil",
    146: "minecraft:trapped_chest",
    147: "minecraft:light_weighted_pressure_plate",
    148: "minecraft:heavy_weighted_pressure_plate",
    149: "minecraft:unpowered_comparator",
    150: "minecraft:powered_comparator",
    151: "minecraft:daylight_detector",
    152: "minecraft:redstone_block",
    153: "minecraft:quartz_ore",
    154: "minecraft:hopper",
    155: "minecraft:quartz_block",
    156: "minecraft:quartz_stairs",
    157: "minecraft:activator_rail",
    158: "minecraft:dropper",
    159: "minecraft:stained_hardened_clay",
    160: "minecraft:stained_glass_pane",
    161: "minecraft:leaves2",
    162: "minecraft:log2",
    163: "minecraft:acacia_stairs",
    164: "minecraft:dark_oak_stairs",
    165: "minecraft:slime",
    167: "minecraft:iron_trapdoor",
    168: "minecraft:prismarine",
    169: "minecraft:sea_lantern",
    170: "minecraft:hay_block",
    171: "minecraft:carpet",
    172: "minecraft:hardened_clay",
    173: "minecraft:coal_block",
    174: "minecraft:packed_ice",
    175: "minecraft:double_plant",
    176: "minecraft:standing_banner",
    177: "minecraft:wall_banner",
    179: "minecraft:red_sandstone",
    180: "minecraft:red_sandstone_stairs",
    181: "minecraft:double_stone_slab2",
    182: "minecraft:stone_slab2",
    183: "minecraft:spruce_fence_gate",
    184: "minecraft:birch_fence_gate",
    185: "minecraft:jungle_fence_gate",
    186: "minecraft:dark_oak_fence_gate",
    187: "minecraft:acacia_fence_gate",
    188: "minecraft:spruce_fence",
    189: "minecraft:birch_fence",
    190: "minecraft:jungle_fence",
    191: "minecraft:dark_oak_fence",
    192: "minecraft:acacia_fence",
    193: "minecraft:spruce_door",
    194: "minecraft:birch_door",
    195: "minecraft:jungle_door",
    196: "minecraft:acacia_door",
    197: "minecraft:dark_oak_door",
    198: "minecraft:end_rod",
    199: "minecraft:chorus_plant",
    200: "minecraft:chorus_flower",
    201: "minecraft:purpur_block",
    202: "minecraft:purpur_pillar",
    203: "minecraft:purpur_stairs",
    204: "minecraft:purpur_double_slab",
    205: "minecraft:purpur_slab",
    206: "minecraft:end_bricks",
    207: "minecraft:beetroots",
    208: "minecraft:grass_path",
    209: "minecraft:end_gateway",
    210: "minecraft:repeating_command_block",
    211: "minecraft:chain_command_block",
    212: "minecraft:frosted_ice",
    213: "minecraft:magma",
    214: "minecraft:nether_wart_block",
    215: "minecraft:red_nether_brick",
    216: "minecraft:bone_block",
    217: "minecraft:structure_void",
    218: "minecraft:observer",
    219: "minecraft:white_shulker_box",
    220: "minecraft:orange_shulker_box",
    221: "minecraft:magenta_shulker_box",
    222: "minecraft:light_blue_shulker_box",
    223: "minecraft:yellow_shulker_box",
    224: "minecraft:lime_shulker_box",
    225: "minecraft:pink_shulker_box",
    226: "minecraft:gray_shulker_box",
    227: "minecraft:silver_shulker_box",
    228: "minecraft:cyan_shulker_box",
    229: "minecraft:purple_shulker_box",
    230: "minecraft:blue_shulker_box",
    231: "minecraft:brown_shulker_box",
    232: "minecraft:green_shulker_box",
    233: "minecraft:red_shulker_box",
    234: "minecraft:black_shulker_box",
    235: "minecraft:white_glazed_terracotta",
    236: "minecraft:orange_glazed_terracotta",
    237: "minecraft:magenta_glazed_terracotta",
    238: "minecraft:light_blue_glazed_terracotta",
    239: "minecraft:yellow_glazed_terracotta",
    240: "minecraft:lime_glazed_terracotta",
    241: "minecraft:pink_glazed_terracotta",
    242: "minecraft:gray_glazed_terracotta",
    243: "minecraft:silver_glazed_terracotta",
    244: "minecraft:cyan_glazed_terracotta",
    245: "minecraft:purple_glazed_terracotta",
    246: "minecraft:blue_glazed_terracotta",
    247: "minecraft:brown_glazed_terracotta",
    248: "minecraft:green_glazed_terracotta",
    249: "minecraft:red_glazed_terracotta",
    250: "minecraft:black_glazed_terracotta",
    251: "minecraft:concrete",
    252: "minecraft:concrete_powder",
}


@dataclass
class ParsedStructure:
    source_format: str
    width: int
    height: int
    length: int
    palette: List[str]
    flat_blocks: np.ndarray

    @property
    def volume(self) -> int:
        return self.width * self.height * self.length


class VolumeLimitExceeded(NBTError):
    def __init__(self, width: int, height: int, length: int, volume: int, limit: int):
        super().__init__(f"volume {volume} exceeds limit {limit}: {width}x{height}x{length}")
        self.width = width
        self.height = height
        self.length = length
        self.volume = volume
        self.limit = limit


def parse_schematic_payload(payload: bytes, max_volume: int | None = None) -> ParsedStructure:
    nbt_file = decode_gzip_nbt(payload)
    root = nbt_file.root
    if not isinstance(root, dict):
        raise NBTError("NBT root is not a compound")
    if set(root.keys()) == {"Schematic"} and isinstance(root.get("Schematic"), dict):
        root = root["Schematic"]
    _check_volume_limit(root, max_volume)
    if "Palette" in root and "BlockData" in root:
        return _parse_sponge_schem(root)
    if "Blocks" in root and isinstance(root.get("Blocks"), dict):
        blocks = root["Blocks"]
        if isinstance(blocks, dict) and "Palette" in blocks and "Data" in blocks:
            return _parse_litematica_schem(root)
    if "Regions" in root:
        return _parse_litematic(root)
    if "Blocks" in root and "Data" in root:
        return _parse_legacy_schematic(root)
    if "size" in root and "palette" in root and "blocks" in root:
        return _parse_structure_nbt(root)
    raise NBTError(f"unsupported schematic keys: {sorted(root.keys())[:30]}")


def _check_volume_limit(root: Dict[str, Any], max_volume: int | None) -> None:
    if not max_volume:
        return
    if all(k in root for k in ("Width", "Height", "Length")):
        width, height, length = _require_dims(root)
    elif "size" in root:
        width, height, length = _require_structure_size(root["size"])
    else:
        return
    volume = width * height * length
    if volume > max_volume:
        raise VolumeLimitExceeded(width, height, length, volume, max_volume)


def _require_dims(root: Dict[str, Any]) -> tuple[int, int, int]:
    try:
        width = int(root["Width"])
        height = int(root["Height"])
        length = int(root["Length"])
    except KeyError as exc:
        raise NBTError(f"missing dimension key: {exc}") from exc
    if width <= 0 or height <= 0 or length <= 0:
        raise NBTError(f"invalid dimensions: {width}x{height}x{length}")
    return width, height, length


def _require_structure_size(value: Any) -> tuple[int, int, int]:
    if not isinstance(value, list) or len(value) != 3:
        raise NBTError("structure size is not a 3-element list")
    width, height, length = (int(value[0]), int(value[1]), int(value[2]))
    if width <= 0 or height <= 0 or length <= 0:
        raise NBTError(f"invalid structure size: {width}x{height}x{length}")
    return width, height, length


def _dim_value(value: Any) -> int:
    if isinstance(value, dict):
        for key in ("value", "Value"):
            if key in value:
                return int(value[key])
        raise NBTError("dimension compound has no value field")
    return int(value)


def _require_litematica_size(value: Any) -> tuple[int, int, int]:
    if not isinstance(value, dict):
        raise NBTError("litematic region Size is not a compound")
    try:
        width = abs(_dim_value(value["x"]))
        height = abs(_dim_value(value["y"]))
        length = abs(_dim_value(value["z"]))
    except KeyError as exc:
        raise NBTError(f"missing litematic Size key: {exc}") from exc
    if width <= 0 or height <= 0 or length <= 0:
        raise NBTError(f"invalid litematic size: {width}x{height}x{length}")
    return width, height, length


def _parse_sponge_schem(root: Dict[str, Any]) -> ParsedStructure:
    width, height, length = _require_dims(root)
    volume = width * height * length
    palette_compound = root["Palette"]
    if not isinstance(palette_compound, dict):
        raise NBTError("Palette is not a compound")
    max_palette_id = max((int(v) for v in palette_compound.values()), default=-1)
    palette = [f"missing_palette:{i}" for i in range(max_palette_id + 1)]
    for state, idx in palette_compound.items():
        idx = int(idx)
        if idx < 0:
            raise NBTError(f"negative palette id for {state}: {idx}")
        while idx >= len(palette):
            palette.append(f"missing_palette:{len(palette)}")
        palette[idx] = normalize_block_state(state)
    block_data = root["BlockData"]
    if not isinstance(block_data, (bytes, bytearray)):
        raise NBTError("BlockData is not a byte array")
    blocks = np.fromiter(_iter_varints(block_data, volume), dtype=np.int32, count=volume)
    if len(blocks) != volume:
        raise NBTError(f"decoded {len(blocks)} blocks, expected {volume}")
    if len(palette) == 0:
        raise NBTError("empty palette")
    if int(blocks.max(initial=0)) >= len(palette):
        raise NBTError("BlockData references palette id outside Palette")
    return ParsedStructure("sponge_schem", width, height, length, palette, blocks)


def _parse_litematica_schem(root: Dict[str, Any]) -> ParsedStructure:
    width, height, length = _require_dims(root)
    volume = width * height * length
    blocks_root = root["Blocks"]
    if not isinstance(blocks_root, dict):
        raise NBTError("Blocks is not a compound")
    palette_compound = blocks_root["Palette"]
    if not isinstance(palette_compound, dict):
        raise NBTError("Blocks.Palette is not a compound")
    max_palette_id = max((int(v) for v in palette_compound.values()), default=-1)
    palette = [f"missing_palette:{i}" for i in range(max_palette_id + 1)]
    for state, idx in palette_compound.items():
        idx = int(idx)
        if idx < 0:
            raise NBTError(f"negative palette id for {state}: {idx}")
        while idx >= len(palette):
            palette.append(f"missing_palette:{len(palette)}")
        palette[idx] = normalize_block_state(state)
    block_data = blocks_root["Data"]
    if not isinstance(block_data, (bytes, bytearray)):
        raise NBTError("Blocks.Data is not a byte array")
    if len(block_data) == volume:
        blocks = np.frombuffer(bytes(block_data), dtype=np.uint8).astype(np.int32)
        if int(blocks.max(initial=0)) >= len(palette):
            raise NBTError("Blocks.Data references palette id outside Blocks.Palette")
    else:
        blocks = _unpack_litematica_block_data(block_data, volume, len(palette))
    return ParsedStructure("litematica_schem", width, height, length, palette, blocks)


def _parse_litematic(root: Dict[str, Any]) -> ParsedStructure:
    regions_root = root.get("Regions")
    if not isinstance(regions_root, dict) or not regions_root:
        raise NBTError("litematic file has no Regions compound")
    if len(regions_root) != 1:
        return _parse_multi_region_litematic(regions_root)
    region_name, region = next(iter(regions_root.items()))
    if not isinstance(region, dict):
        raise NBTError(f"litematic region {region_name!r} is not a compound")
    return _parse_litematic_region(region, "litematic")


def _parse_litematic_region(region: Dict[str, Any], source_format: str) -> ParsedStructure:
    width, height, length = _require_litematica_size(region.get("Size"))
    volume = width * height * length
    raw_palette = region.get("BlockStatePalette")
    raw_states = region.get("BlockStates")
    if not isinstance(raw_palette, list):
        raise NBTError("litematic BlockStatePalette is not a list")
    if not isinstance(raw_states, list):
        raise NBTError("litematic BlockStates is not a long array")
    palette = [_structure_palette_state(item) for item in raw_palette]
    if not palette:
        raise NBTError("empty litematic palette")
    blocks = _unpack_litematica_block_states(raw_states, volume, len(palette))
    return ParsedStructure(source_format, width, height, length, palette, blocks)


def _parse_multi_region_litematic(regions_root: Dict[str, Any]) -> ParsedStructure:
    parsed_regions: list[tuple[tuple[int, int, int], tuple[int, int, int], ParsedStructure]] = []
    for name, region in regions_root.items():
        if not isinstance(region, dict):
            raise NBTError(f"litematic region {name!r} is not a compound")
        position = region.get("Position", {"x": 0, "y": 0, "z": 0})
        if not isinstance(position, dict):
            raise NBTError(f"litematic region {name!r} Position is not a compound")
        parsed = _parse_litematic_region(region, "litematic_region")
        origin = (_dim_value(position.get("x", 0)), _dim_value(position.get("y", 0)), _dim_value(position.get("z", 0)))
        parsed_regions.append((origin, (parsed.width, parsed.height, parsed.length), parsed))

    mins = [min(origin[axis] for origin, _, _ in parsed_regions) for axis in range(3)]
    maxs = [
        max(origin[axis] + dims[axis] for origin, dims, _ in parsed_regions)
        for axis in range(3)
    ]
    width, height, length = (maxs[0] - mins[0], maxs[1] - mins[1], maxs[2] - mins[2])
    volume = width * height * length
    palette: list[str] = []
    palette_ids: dict[str, int] = {}
    palette_ids["minecraft:air"] = 0
    palette.append("minecraft:air")
    flat_blocks = np.zeros(volume, dtype=np.int32)
    for origin, _, parsed in parsed_regions:
        offset = (origin[0] - mins[0], origin[1] - mins[1], origin[2] - mins[2])
        local_air_ids = {idx for idx, state in enumerate(parsed.palette) if is_air_state(state)}
        for local_id, state in enumerate(parsed.palette):
            if local_id in local_air_ids:
                continue
            if state not in palette_ids:
                palette_ids[state] = len(palette)
                palette.append(state)
            mapped_id = palette_ids[state]
            indices = np.nonzero(parsed.flat_blocks == local_id)[0].astype(np.int64)
            if not len(indices):
                continue
            layer = parsed.width * parsed.length
            y = indices // layer
            rem = indices - y * layer
            z = rem // parsed.width
            x = rem - z * parsed.width
            gx = x + offset[0]
            gy = y + offset[1]
            gz = z + offset[2]
            flat_blocks[gy * width * length + gz * width + gx] = mapped_id
    return ParsedStructure("litematic_multi_region", width, height, length, palette, flat_blocks)


def _unpack_litematica_block_states(raw_states: list[Any], volume: int, palette_size: int) -> np.ndarray:
    bits = max(2, (max(1, palette_size) - 1).bit_length())
    mask = (1 << bits) - 1
    out = np.zeros(volume, dtype=np.int32)
    longs = []
    for raw in raw_states:
        value = int(raw)
        if value < 0:
            value += 1 << 64
        longs.append(value)
    for idx in range(volume):
        bit_index = idx * bits
        long_index = bit_index >> 6
        start_bit = bit_index & 63
        if long_index >= len(longs):
            raise NBTError(f"BlockStates decoded {idx} blocks, expected {volume}")
        value = longs[long_index] >> start_bit
        spill = start_bit + bits - 64
        if spill > 0:
            if long_index + 1 >= len(longs):
                raise NBTError(f"BlockStates decoded {idx} blocks, expected {volume}")
            value |= longs[long_index + 1] << (bits - spill)
        out[idx] = value & mask
    if int(out.max(initial=0)) >= palette_size:
        raise NBTError("BlockStates references palette id outside BlockStatePalette")
    return out


def _unpack_litematica_block_data(data: bytes | bytearray, volume: int, palette_size: int) -> np.ndarray:
    bits = max(2, (max(1, palette_size) - 1).bit_length())
    values_per_long = max(1, 64 // bits)
    mask = (1 << bits) - 1
    if len(data) % 8 != 0:
        raise NBTError(f"Blocks.Data byte length is not a multiple of 8: {len(data)}")
    longs = np.frombuffer(bytes(data), dtype=">i8").astype(np.uint64, copy=False)
    out = np.zeros(volume, dtype=np.int32)
    cursor = 0
    for raw in longs.tolist():
        value = int(raw)
        for idx in range(values_per_long):
            if cursor >= volume:
                return out
            out[cursor] = (value >> (idx * bits)) & mask
            cursor += 1
    if cursor < volume:
        raise NBTError(f"Blocks.Data decoded {cursor} blocks, expected {volume}")
    if int(out.max(initial=0)) >= palette_size:
        raise NBTError("Blocks.Data references palette id outside Blocks.Palette")
    return out


def _iter_varints(data: bytes | bytearray, limit: int) -> Iterable[int]:
    value = 0
    shift = 0
    count = 0
    for raw in data:
        value |= (raw & 0x7F) << shift
        if (raw & 0x80) == 0:
            yield value
            count += 1
            if count >= limit:
                return
            value = 0
            shift = 0
        else:
            shift += 7
            if shift > 35:
                raise NBTError("varint is too long")
    if shift:
        raise NBTError("truncated varint at end of BlockData")


def _parse_legacy_schematic(root: Dict[str, Any]) -> ParsedStructure:
    width, height, length = _require_dims(root)
    volume = width * height * length
    blocks_raw = root["Blocks"]
    data_raw = root["Data"]
    if len(blocks_raw) != volume:
        raise NBTError(f"Blocks length {len(blocks_raw)} != volume {volume}")
    if len(data_raw) != volume:
        raise NBTError(f"Data length {len(data_raw)} != volume {volume}")

    block_ids = _legacy_array(blocks_raw, "Blocks").astype(np.uint16)
    add_blocks = root.get("AddBlocks") or root.get("Add")
    if isinstance(add_blocks, (bytes, bytearray)):
        block_ids = block_ids + (_unpack_add_blocks(add_blocks, volume).astype(np.uint16) << 8)
    data_vals = _legacy_array(data_raw, "Data").astype(np.uint16) & 0x0F

    id_to_name = _legacy_id_mapping(root)
    combined = (block_ids.astype(np.uint32) << 4) | data_vals.astype(np.uint32)
    unique, inverse = np.unique(combined, return_inverse=True)
    palette = []
    for packed in unique.tolist():
        block_id = int(packed >> 4)
        data = int(packed & 0x0F)
        name = id_to_name.get(block_id)
        if name:
            if data:
                palette.append(f"{normalize_block_state(name)}[legacy_data={data}]")
            else:
                palette.append(normalize_block_state(name))
        else:
            palette.append(f"legacy:{block_id}:{data}")
    return ParsedStructure("legacy_schematic", width, height, length, palette, inverse.astype(np.int32))


def _legacy_array(value: Any, name: str) -> np.ndarray:
    if isinstance(value, (bytes, bytearray)):
        return np.frombuffer(value, dtype=np.uint8)
    if isinstance(value, list):
        return np.asarray(value, dtype=np.uint16)
    raise NBTError(f"{name} is not a byte array or list")


def _parse_structure_nbt(root: Dict[str, Any]) -> ParsedStructure:
    width, height, length = _require_structure_size(root["size"])
    volume = width * height * length
    raw_palette = root["palette"]
    raw_blocks = root["blocks"]
    if not isinstance(raw_palette, list):
        raise NBTError("structure palette is not a list")
    if not isinstance(raw_blocks, list):
        raise NBTError("structure blocks is not a list")
    palette = [_structure_palette_state(item) for item in raw_palette]
    if not palette:
        raise NBTError("empty structure palette")
    flat_blocks = np.zeros(volume, dtype=np.int32)
    for item in raw_blocks:
        if not isinstance(item, dict):
            raise NBTError("structure block entry is not a compound")
        pos = item.get("pos")
        if not isinstance(pos, list) or len(pos) != 3:
            raise NBTError("structure block position is not a 3-element list")
        x, y, z = int(pos[0]), int(pos[1]), int(pos[2])
        if not (0 <= x < width and 0 <= y < height and 0 <= z < length):
            raise NBTError(f"structure block position out of bounds: {pos}")
        state = int(item.get("state", 0))
        if state < 0 or state >= len(palette):
            raise NBTError(f"structure block state out of palette range: {state}")
        flat_blocks[y * width * length + z * width + x] = state
    return ParsedStructure("structure_nbt", width, height, length, palette, flat_blocks)


def _structure_palette_state(item: Any) -> str:
    if not isinstance(item, dict):
        raise NBTError("structure palette entry is not a compound")
    name = normalize_block_state(str(item.get("Name", "unknown:block")))
    properties = item.get("Properties")
    if not isinstance(properties, dict) or not properties:
        return name
    parts = [f"{key}={properties[key]}" for key in sorted(properties)]
    return f"{name}[{','.join(parts)}]"


def _unpack_add_blocks(raw: bytes | bytearray, volume: int) -> np.ndarray:
    packed = np.frombuffer(raw, dtype=np.uint8)
    out = np.zeros(volume, dtype=np.uint8)
    even = min((volume + 1) // 2, len(packed))
    odd = min(volume // 2, len(packed))
    out[0 : even * 2 : 2] = packed[:even] & 0x0F
    out[1 : odd * 2 : 2] = (packed[:odd] >> 4) & 0x0F
    return out


def _legacy_id_mapping(root: Dict[str, Any]) -> Dict[int, str]:
    mapping: Dict[int, str] = dict(LEGACY_ID_TO_NAME)
    for key in ("SchematicaMapping", "SchematicMapping", "BlockIDs", "BlockMapping"):
        value = root.get(key)
        if not isinstance(value, dict):
            continue
        for name, idx in value.items():
            try:
                block_id = int(idx)
            except (TypeError, ValueError):
                continue
            mapping[block_id] = normalize_block_state(str(name))
    return mapping


def normalize_block_state(state: str) -> str:
    state = state.strip()
    if not state:
        return "unknown:block"
    if ":" not in state and not state.startswith("legacy:"):
        state = "minecraft:" + state
    return state


def sparse_non_air(parsed: ParsedStructure) -> tuple[np.ndarray, np.ndarray]:
    palette = parsed.palette
    air_ids = {idx for idx, state in enumerate(palette) if is_air_state(state)}
    if air_ids:
        mask = np.ones(parsed.flat_blocks.shape, dtype=bool)
        for air_id in air_ids:
            mask &= parsed.flat_blocks != air_id
    else:
        mask = np.ones(parsed.flat_blocks.shape, dtype=bool)
    flat_indices = np.nonzero(mask)[0].astype(np.int64)
    block_ids = parsed.flat_blocks[flat_indices].astype(np.int32)
    width = parsed.width
    layer = parsed.width * parsed.length
    y = flat_indices // layer
    rem = flat_indices - y * layer
    z = rem // width
    x = rem - z * width
    coords = np.stack([x, y, z], axis=1).astype(np.int32)
    return coords, block_ids


def is_air_state(state: str) -> bool:
    base = state.split("[", 1)[0]
    return base in AIR_STATES or state in AIR_STATES or state_is_placeholder_air(state)
