from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, deque
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Sequence

import numpy as np

if TYPE_CHECKING:
    from .schematic import ParsedStructure


REDSTONE_WORDS = re.compile(r"\b(redstone|command|commands|piston|observer|flying machine|machine)\b", re.I)
PIXEL_WORDS = re.compile(r"\b(pixel|map art|mapart|sprite|logo)\b", re.I)
NATURE_WORDS = re.compile(r"\b(tree|terrain|island|cave|mountain|landscape|organic|nature|forest)\b", re.I)
BUILDING_WORDS = re.compile(
    r"\b(house|home|building|castle|tower|temple|base|spawn|shop|mansion|"
    r"villa|hut|cottage|medieval|modern|city|fort|palace|church|bridge)\b",
    re.I,
)
SCULPTURE_WORDS = re.compile(r"\b(statue|sculpture|dragon|robot|organic|3d art|art)\b", re.I)
VEHICLE_WORDS = re.compile(
    r"\b(ship|boat|airship|aircraft|airplane|plane|car|truck|tank|spaceship|rocket|"
    r"starfighter|fighter|helicopter|tractor|zeppelin|blimp|bus|tram|locomotive|"
    r"vehicle|airbus|boeing|jet|bomber|airliner|galleon|corvette|tanker)\b",
    re.I,
)

REDSTONE_BLOCK_WORDS = (
    "redstone",
    "command_block",
    "repeater",
    "comparator",
    "piston",
    "observer",
    "hopper",
    "dropper",
    "dispenser",
)
NATURE_BLOCK_WORDS = ("leaves", "log", "grass", "dirt", "podzol", "water", "vine", "moss", "mushroom")
BUILDING_BLOCK_WORDS = (
    "stairs",
    "slab",
    "door",
    "trapdoor",
    "glass",
    "pane",
    "fence",
    "wall",
    "hut",
    "colony",
    "townhall",
    "brick",
    "planks",
)


def metadata_text(metadata: Dict[str, Any] | None) -> str:
    if not metadata:
        return ""
    parts = []
    for key in ("title", "subtitle", "description", "user"):
        value = metadata.get(key)
        if isinstance(value, str):
            parts.append(value)
    tags = metadata.get("tags")
    if isinstance(tags, list):
        parts.extend(str(x) for x in tags)
    elif isinstance(tags, str):
        parts.append(tags)
    return "\n".join(parts)


def state_block_name(state: str) -> str:
    return state.lower().split("[", 1)[0]


def state_has_property(state: str, key: str, value: str | None = None) -> bool:
    if "[" not in state or "]" not in state:
        return False
    props = state.split("[", 1)[1].split("]", 1)[0].lower()
    prefix = f"{key.lower()}="
    for item in props.split(","):
        item = item.strip()
        if not item.startswith(prefix):
            continue
        if value is None:
            return True
        return item[len(prefix) :] == value.lower()
    return False


def state_name_contains_any(state: str, words: Sequence[str]) -> bool:
    name = state_block_name(state)
    return any(word in name for word in words)


def state_is_liquid(state: str) -> bool:
    name = state_block_name(state)
    if name in {
        "minecraft:water",
        "minecraft:flowing_water",
        "minecraft:lava",
        "minecraft:flowing_lava",
        "minecraft:bubble_column",
    }:
        return True
    return state_has_property(state, "waterlogged", "true")


def state_is_placeholder_air(state: str) -> bool:
    name = state_block_name(state)
    return name in {
        "minecraft:air",
        "minecraft:cave_air",
        "minecraft:void_air",
        "minecraft:structure_void",
        "minecolonies:blocksolidsubstitution",
        "minecolonies:blocksubstitution",
        "structurize:blocksolidsubstitution",
        "structurize:blocksubstitution",
    }


def infer_labels(
    parsed: ParsedStructure,
    coords: np.ndarray,
    block_ids: np.ndarray,
    metadata: Dict[str, Any] | None,
) -> List[str]:
    text = metadata_text(metadata)
    labels = set()
    palette = parsed.palette
    used_states = [palette[i] for i in sorted(set(block_ids.tolist())) if 0 <= i < len(palette)]
    joined_blocks = "\n".join(used_states)
    ratios = block_category_ratios(palette, block_ids)

    if REDSTONE_WORDS.search(text) or _contains_any(joined_blocks, REDSTONE_BLOCK_WORDS):
        labels.add("redstone")
    if PIXEL_WORDS.search(text):
        labels.add("pixel_art")
    if NATURE_WORDS.search(text) or ratios["vegetation"] >= 0.08 or ratios["natural"] >= 0.55:
        labels.add("natural")
    if BUILDING_WORDS.search(text) or _contains_any(joined_blocks, BUILDING_BLOCK_WORDS):
        labels.add("building")
    if SCULPTURE_WORDS.search(text):
        labels.add("sculpture")
    if VEHICLE_WORDS.search(text):
        labels.add("vehicle")

    if coords.size:
        bbox = bbox_dims(coords)
        min_dim = min(bbox)
        max_dim = max(bbox)
        if min_dim <= 2 and max_dim >= 16:
            labels.add("flat_art_or_map")
            if "pixel_art" not in labels:
                labels.add("pixel_art")
        leaf_count = _state_count(used_states, ("leaves",))
        log_count = _state_count(used_states, ("log", "stem"))
        if leaf_count and log_count and ratios["vegetation"] >= 0.02:
            labels.add("tree_or_vegetation")
            labels.add("natural")

    if not labels:
        labels.add("unknown")
    return sorted(labels)


def _contains_any(text: str, words: Sequence[str]) -> bool:
    return any(state_name_contains_any(line, words) for line in text.splitlines())


def _state_count(states: Iterable[str], words: Sequence[str]) -> int:
    count = 0
    for state in states:
        if state_name_contains_any(state, words):
            count += 1
    return count


def block_category_ratios(palette: Sequence[str], block_ids: np.ndarray) -> Dict[str, float]:
    totals = {"building": 0, "natural": 0, "vegetation": 0, "redstone": 0}
    if len(block_ids) == 0:
        return {key: 0.0 for key in totals}
    ids, nums = np.unique(block_ids, return_counts=True)
    for idx, num in zip(ids.tolist(), nums.tolist()):
        if idx < 0 or idx >= len(palette):
            continue
        state = palette[idx]
        if state_name_contains_any(state, BUILDING_BLOCK_WORDS):
            totals["building"] += int(num)
        if state_is_liquid(state) or state_name_contains_any(state, NATURE_BLOCK_WORDS):
            totals["natural"] += int(num)
        if state_name_contains_any(state, ("leaves", "log", "stem", "vine", "mushroom")):
            totals["vegetation"] += int(num)
        if state_name_contains_any(state, REDSTONE_BLOCK_WORDS):
            totals["redstone"] += int(num)
    denom = float(len(block_ids))
    return {key: value / denom for key, value in totals.items()}


def bbox_dims(coords: np.ndarray) -> tuple[int, int, int]:
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    dims = (maxs - mins + 1).astype(int)
    return int(dims[0]), int(dims[1]), int(dims[2])


def block_entropy(block_ids: np.ndarray) -> float:
    if len(block_ids) == 0:
        return 0.0
    _, counts = np.unique(block_ids, return_counts=True)
    probs = counts.astype(np.float64) / float(len(block_ids))
    return float(-(probs * np.log2(probs)).sum())


def occupancy_hash(coords: np.ndarray, shape: Sequence[int]) -> str:
    h = hashlib.sha1()
    h.update(np.asarray(shape, dtype=np.int32).tobytes())
    h.update(np.asarray(coords, dtype=np.int32).tobytes())
    return h.hexdigest()


def block_hash(coords: np.ndarray, block_ids: np.ndarray, shape: Sequence[int], palette: Sequence[str]) -> str:
    h = hashlib.sha1()
    h.update(np.asarray(shape, dtype=np.int32).tobytes())
    h.update(np.asarray(coords, dtype=np.int32).tobytes())
    h.update(np.asarray(block_ids, dtype=np.int32).tobytes())
    for item in palette:
        h.update(item.encode("utf-8", errors="replace"))
        h.update(b"\0")
    return h.hexdigest()


def max_component_ratio(
    coords: np.ndarray,
    shape: Sequence[int],
    non_air_limit: int,
) -> float | None:
    if len(coords) == 0:
        return 0.0
    if len(coords) > non_air_limit:
        return None
    width, height, length = map(int, shape)
    flat = (coords[:, 1] * width * length + coords[:, 2] * width + coords[:, 0]).astype(np.int64)
    remaining = set(int(x) for x in flat.tolist())
    max_size = 0
    layer = width * length
    while remaining:
        start = remaining.pop()
        size = 1
        queue = deque([start])
        while queue:
            cur = queue.popleft()
            y = cur // layer
            rem = cur - y * layer
            z = rem // width
            x = rem - z * width
            neighbors = []
            if x > 0:
                neighbors.append(cur - 1)
            if x + 1 < width:
                neighbors.append(cur + 1)
            if z > 0:
                neighbors.append(cur - width)
            if z + 1 < length:
                neighbors.append(cur + width)
            if y > 0:
                neighbors.append(cur - layer)
            if y + 1 < height:
                neighbors.append(cur + layer)
            for nb in neighbors:
                if nb in remaining:
                    remaining.remove(nb)
                    queue.append(nb)
                    size += 1
        max_size = max(max_size, size)
    return max_size / float(len(coords))


def quality_metrics(
    parsed: ParsedStructure,
    coords: np.ndarray,
    block_ids: np.ndarray,
    connectivity_non_air_limit: int,
) -> Dict[str, Any]:
    volume = parsed.volume
    non_air = int(len(coords))
    air_ratio = 1.0 - (non_air / float(volume)) if volume else 1.0
    metrics: Dict[str, Any] = {
        "shape": [parsed.width, parsed.height, parsed.length],
        "volume": int(volume),
        "non_air": non_air,
        "air_ratio": air_ratio,
        "palette_size": len(parsed.palette),
        "used_palette_size": int(len(set(block_ids.tolist()))) if non_air else 0,
        "block_entropy": block_entropy(block_ids),
        "block_category_ratios": block_category_ratios(parsed.palette, block_ids),
    }
    flags: List[str] = []
    score = 100
    if non_air == 0:
        flags.append("empty")
        score -= 100
    if non_air < 16:
        flags.append("tiny_non_air")
        score -= 40
    if air_ratio > 0.995:
        flags.append("very_sparse")
        score -= 20
    if len(parsed.palette) <= 2:
        flags.append("low_palette_diversity")
        score -= 10
    if non_air:
        bbox = bbox_dims(coords)
        bbox_volume = int(bbox[0] * bbox[1] * bbox[2])
        bbox_fill = non_air / float(max(1, bbox_volume))
        metrics["bbox_shape"] = list(bbox)
        metrics["bbox_volume"] = bbox_volume
        metrics["bbox_fill_ratio"] = bbox_fill
        if bbox_fill < 0.01:
            flags.append("very_low_bbox_fill")
            score -= 10
        component = max_component_ratio(coords, [parsed.width, parsed.height, parsed.length], connectivity_non_air_limit)
        metrics["max_component_ratio"] = component
        if component is not None and component < 0.35:
            flags.append("fragmented")
            score -= 20
        if min(bbox) <= 2 and max(bbox) >= 16:
            flags.append("flat")
    metrics["quality_flags"] = sorted(set(flags))
    metrics["quality_score"] = max(0, score)
    metrics["occupancy_hash"] = occupancy_hash(coords, [parsed.width, parsed.height, parsed.length])
    metrics["block_hash"] = block_hash(coords, block_ids, [parsed.width, parsed.height, parsed.length], parsed.palette)
    return metrics


def palette_counts(palette: Sequence[str], block_ids: np.ndarray) -> Counter[str]:
    counts = Counter()
    if len(block_ids) == 0:
        return counts
    ids, nums = np.unique(block_ids, return_counts=True)
    for idx, num in zip(ids.tolist(), nums.tolist()):
        if 0 <= idx < len(palette):
            counts[palette[idx]] += int(num)
        else:
            counts[f"missing_palette:{idx}"] += int(num)
    return counts
