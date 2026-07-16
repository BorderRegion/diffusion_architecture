from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REQUIRED_SAMPLE_KEYS = ("schema_version", "sample_id", "metadata", "blocks", "semantic", "support", "actions", "previews")
SCHEMA_VERSION = "litai.unified_sample.v1"


@dataclass(frozen=True)
class SchemaValidationResult:
    ok: bool
    errors: tuple[str, ...]


def validate_sample(sample: dict[str, Any]) -> SchemaValidationResult:
    errors: list[str] = []
    for key in REQUIRED_SAMPLE_KEYS:
        if key not in sample:
            errors.append(f"missing key: {key}")
    if sample.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION!r}")
    metadata = sample.get("metadata")
    if not isinstance(metadata, dict):
        errors.append("metadata must be an object")
    else:
        for key in ("source", "license", "size", "orientation", "style", "use"):
            if key not in metadata:
                errors.append(f"metadata missing key: {key}")
        size = metadata.get("size")
        if not (isinstance(size, list) and len(size) == 3 and all(isinstance(v, int) and v > 0 for v in size)):
            errors.append("metadata.size must be a list of three positive ints")
    blocks = sample.get("blocks")
    if not isinstance(blocks, dict):
        errors.append("blocks must be an object")
    else:
        for key in ("path", "format", "coord_key", "block_id_key", "palette_path"):
            if key not in blocks:
                errors.append(f"blocks missing key: {key}")
        if blocks.get("format") != "sparse_npz":
            errors.append("blocks.format must be sparse_npz")
    semantic = sample.get("semantic")
    if not isinstance(semantic, dict):
        errors.append("semantic must be an object")
    else:
        for key in ("path", "format", "semantic_id_key", "mapping_path"):
            if key not in semantic:
                errors.append(f"semantic missing key: {key}")
    support = sample.get("support")
    if not isinstance(support, dict):
        errors.append("support must be an object")
    else:
        if "status" not in support or "metrics" not in support:
            errors.append("support must contain status and metrics")
    actions = sample.get("actions")
    if not isinstance(actions, dict):
        errors.append("actions must be an object")
    else:
        if "status" not in actions:
            errors.append("actions must contain status")
    previews = sample.get("previews")
    if not isinstance(previews, dict):
        errors.append("previews must be an object")
    else:
        for key in ("top", "front", "side", "section"):
            if key not in previews:
                errors.append(f"previews missing key: {key}")
    return SchemaValidationResult(ok=not errors, errors=tuple(errors))


def validate_manifest(manifest: dict[str, Any]) -> SchemaValidationResult:
    errors: list[str] = []
    if manifest.get("schema_version") != "litai.unified_manifest.v1":
        errors.append("manifest schema_version must be litai.unified_manifest.v1")
    if not isinstance(manifest.get("samples"), list):
        errors.append("manifest.samples must be a list")
    if not isinstance(manifest.get("splits"), dict):
        errors.append("manifest.splits must be an object")
    if not isinstance(manifest.get("content_hash"), str):
        errors.append("manifest.content_hash must be a string")
    for idx, sample in enumerate(manifest.get("samples", [])):
        result = validate_sample(sample)
        if not result.ok:
            errors.extend(f"samples[{idx}]: {error}" for error in result.errors)
    return SchemaValidationResult(ok=not errors, errors=tuple(errors))


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
