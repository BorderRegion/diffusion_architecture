from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .mix_generated_samples import load_dense, summarize_variant
from .preview_recon import make_contact_sheet
from .sample_factorized_pipeline import render_sample


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def find_policy(manifest: dict[str, Any], condition: str) -> dict[str, Any]:
    for policy in manifest.get("policies", []):
        if str(policy.get("condition")) == str(condition):
            return policy
    available = [str(policy.get("condition")) for policy in manifest.get("policies", [])]
    raise ValueError(f"condition {condition!r} not found in policy manifest; available={available}")


def normalize_path_text(value: str) -> str:
    return str(value).replace("\\", "/")


def resolve_path(path_text: str, policy_manifest: Path) -> Path:
    text = normalize_path_text(path_text)
    path = Path(text)
    if path.is_absolute():
        return path
    candidates = [
        Path.cwd() / path,
        policy_manifest.parent / path,
        policy_manifest.parent.parent / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def samples_path_from_source(source: str, variant: str, policy_manifest: Path) -> Path:
    source_path = resolve_path(source, policy_manifest)
    if source_path.name == "samples.npz":
        return source_path
    if source_path.name == "summary_all.json":
        return source_path.parent / str(variant) / "samples.npz"
    if source_path.name == "summary.json":
        return source_path.parent / "samples.npz"
    if source_path.is_dir():
        return source_path / str(variant) / "samples.npz"
    return source_path.parent / str(variant) / "samples.npz"


def policy_components(policy: dict[str, Any]) -> list[dict[str, Any]]:
    selection = policy.get("selection_manifest")
    if isinstance(selection, list) and selection:
        return [
            {
                "route": item.get("group") or item.get("route") or item.get("label"),
                "variant": item.get("label") or item.get("variant"),
                "source": item.get("samples_path") or item.get("path") or "",
                "weight": float(item.get("selected", len(item.get("indices", [])) or 1)),
                "indices": item.get("indices", []),
            }
            for item in selection
            if isinstance(item, dict)
        ]
    components = policy.get("components")
    if isinstance(components, list) and components:
        return [dict(component) for component in components]
    source = policy.get("source")
    if not source:
        metrics = policy.get("metrics") if isinstance(policy.get("metrics"), dict) else {}
        source = metrics.get("source")
    if not source:
        raise ValueError(f"policy {policy.get('condition')!r} does not contain source or components")
    return [
        {
            "route": policy.get("route"),
            "variant": policy.get("variant"),
            "source": source,
            "weight": 1.0,
        }
    ]


def counts_from_weights(weights: list[float], available: list[int], total_count: int) -> list[int]:
    weights_arr = np.asarray(weights, dtype=np.float64)
    weights_arr = np.maximum(weights_arr, 0.0)
    if float(weights_arr.sum()) <= 0.0:
        weights_arr[:] = 1.0
    weights_arr = weights_arr / float(weights_arr.sum())
    if int(total_count) <= 0:
        total_count = int(math.ceil(max(float(count) / max(float(weight), 1e-8) for count, weight in zip(available, weights_arr))))
    raw = weights_arr * float(total_count)
    counts = np.floor(raw).astype(np.int64)
    diff = int(total_count) - int(counts.sum())
    if diff > 0:
        order = np.argsort(-(raw - counts))
        for idx in order[:diff]:
            counts[int(idx)] += 1
    elif diff < 0:
        order = np.argsort(raw - counts)
        remaining = -diff
        for idx in order:
            take = min(int(counts[int(idx)]), remaining)
            counts[int(idx)] -= take
            remaining -= take
            if remaining <= 0:
                break
    return [int(value) for value in counts]


def select_dense(dense: np.ndarray, count: int, repeat: bool) -> np.ndarray:
    if int(count) <= 0:
        return dense[:0]
    if int(count) <= len(dense):
        return dense[: int(count)]
    if not repeat:
        raise ValueError(f"requested {count} samples but only {len(dense)} are available")
    repeats = int(math.ceil(int(count) / max(1, len(dense))))
    return np.concatenate([dense] * repeats, axis=0)[: int(count)]


def select_dense_indices(dense: np.ndarray, indices: list[Any]) -> np.ndarray:
    selected = [int(index) for index in indices]
    if not selected:
        return dense[:0]
    if min(selected) < 0 or max(selected) >= len(dense):
        raise ValueError(f"selection indices out of bounds for {len(dense)} samples: {selected}")
    if len(set(selected)) != len(selected):
        raise ValueError(f"selection indices contain duplicates: {selected}")
    return dense[np.asarray(selected, dtype=np.int64)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply a decode policy manifest to build an evaluated dense sample set.")
    parser.add_argument("--policy-manifest", type=Path, required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--total-count", type=int, default=0)
    parser.add_argument("--no-repeat", action="store_true")
    parser.add_argument("--variant", default="")
    parser.add_argument("--preview-count", type=int, default=16)
    parser.add_argument("--panel", type=int, default=220)
    parser.add_argument("--thumb-width", type=int, default=360)
    parser.add_argument("--max-points", type=int, default=120_000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    manifest = load_json(args.policy_manifest)
    policy = find_policy(manifest, args.condition)
    components = policy_components(policy)
    loaded = []
    for component in components:
        source = str(component.get("source") or "")
        variant = str(component.get("variant") or policy.get("variant") or "")
        samples_path = samples_path_from_source(source, variant, args.policy_manifest)
        dense = load_dense(samples_path)
        indices = component.get("indices")
        if indices is not None and not isinstance(indices, list):
            raise ValueError(f"indices must be a list for component {variant!r}")
        loaded.append(
            {
                "route": component.get("route"),
                "variant": variant,
                "source": source,
                "samples_path": samples_path,
                "weight": float(component.get("weight", 1.0)),
                "indices": indices,
                "dense": dense,
            }
        )
    indexed_policy = all(item.get("indices") is not None for item in loaded)
    counts = (
        [len(item["indices"]) for item in loaded]
        if indexed_policy
        else counts_from_weights(
            [float(item["weight"]) for item in loaded],
            [int(len(item["dense"])) for item in loaded],
            int(args.total_count),
        )
    )
    if indexed_policy and int(args.total_count) > 0 and sum(counts) != int(args.total_count):
        raise ValueError(f"indexed policy selects {sum(counts)} samples, but --total-count={args.total_count}")
    manifest_rows = []
    dense_parts = []
    for item, count in zip(loaded, counts):
        selected = (
            select_dense_indices(item["dense"], item["indices"])
            if indexed_policy
            else select_dense(item["dense"], count, repeat=not bool(args.no_repeat))
        )
        dense_parts.append(selected)
        manifest_item = {
            "route": item["route"],
            "variant": item["variant"],
            "source": item["source"],
            "samples_path": str(item["samples_path"]),
            "weight": float(item["weight"]),
            "available": int(len(item["dense"])),
            "selected": int(len(selected)),
        }
        if indexed_policy:
            manifest_item["indices"] = [int(index) for index in item["indices"]]
        manifest_rows.append(manifest_item)
    if not dense_parts:
        raise ValueError("policy selected no samples")
    dense_mixed = np.concatenate(dense_parts, axis=0)
    variant_name = args.variant or f"policy_{args.condition}"
    masks = [row != 0 for row in dense_mixed]
    report = summarize_variant(variant_name, masks)

    out_dir = args.output_dir / variant_name
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "samples.npz", dense=dense_mixed)
    colors_table = np.asarray([(255, 255, 255), (94, 92, 87)], dtype=np.uint8)
    image_paths = []
    for idx, mask in enumerate(masks[: int(args.preview_count)]):
        dense = np.zeros(mask.shape, dtype=np.int16)
        dense[mask] = 1
        out_path = out_dir / f"sample_{idx:03d}.png"
        render_sample(dense, colors_table, report["samples"][idx], out_path, args.panel, args.max_points, args.seed + idx)
        image_paths.append(out_path)
    make_contact_sheet(image_paths, out_dir / "contact_sheet.png", thumb_width=args.thumb_width)

    payload = {
        "variant": variant_name,
        "condition": args.condition,
        "policy": policy,
        "mix_manifest": manifest_rows,
        **report,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary_row = {"variant": variant_name, **report["average"]}
    (args.output_dir / "summary_all.json").write_text(json.dumps([summary_row], ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output_dir / "applied_policy.json").write_text(
        json.dumps({"condition": args.condition, "policy": policy, "mix_manifest": manifest_rows}, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output_dir": str(args.output_dir), "summary": summary_row, "mix_manifest": manifest_rows}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
