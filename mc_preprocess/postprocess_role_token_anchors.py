from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .preview_recon import make_contact_sheet
from .sample_role_token_masked_transformer import evaluate_samples, render_role_sample, roles_to_dense, tokens_to_roles
from .sample_role_token_hier_pipeline import dilate_3d
from .structure_metrics import average_numeric, connected_components


def load_tokens(path: Path, key: str = "tokens") -> np.ndarray:
    arrays = np.load(path, allow_pickle=False)
    try:
        if key not in arrays.files:
            raise ValueError(f"{path} does not contain {key!r}")
        out = arrays[key].astype(np.int16, copy=True)
    finally:
        arrays.close()
    if out.ndim != 4:
        raise ValueError(f"expected {key} shape (N,D,H,W), got {out.shape}")
    return out


def load_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def largest_component_mask(mask: np.ndarray) -> np.ndarray:
    comps = connected_components(mask)
    if not comps:
        return np.zeros_like(mask, dtype=bool)
    comp = max(comps, key=lambda item: int(item.shape[0]))
    out = np.zeros_like(mask, dtype=bool)
    out[comp[:, 0], comp[:, 1], comp[:, 2]] = True
    return out


def coarse_anchor_to_fine(coarse_tokens: np.ndarray, fine_size: int, mode: str, dilate: int) -> np.ndarray:
    coarse_occ = np.asarray(coarse_tokens) >= 4
    anchors: list[np.ndarray] = []
    for row in coarse_occ:
        anchor = largest_component_mask(row) if str(mode) == "largest" else row.copy()
        factor = int(fine_size) // int(row.shape[-1])
        if factor <= 0 or int(fine_size) % int(row.shape[-1]) != 0:
            raise ValueError(f"cannot expand coarse size {row.shape[-1]} to fine size {fine_size}")
        fine = np.repeat(np.repeat(np.repeat(anchor, factor, axis=0), factor, axis=1), factor, axis=2)
        fine = dilate_3d(fine, int(dilate))
        anchors.append(fine)
    return np.stack(anchors, axis=0).astype(bool, copy=False)


def clean_one(
    fine_tokens: np.ndarray,
    anchor: np.ndarray,
    min_component_tokens: int,
    keep_largest_if_no_anchor: bool,
) -> tuple[np.ndarray, dict[str, float]]:
    tokens = np.asarray(fine_tokens, dtype=np.int16).copy()
    occ = tokens >= 4
    comps = connected_components(occ)
    keep = np.zeros_like(occ, dtype=bool)
    removed_components = 0
    removed_tokens = 0
    anchored_components = 0
    small_kept_components = 0
    largest = max((int(comp.shape[0]) for comp in comps), default=0)
    for comp in comps:
        size = int(comp.shape[0])
        comp_mask = np.zeros_like(occ, dtype=bool)
        comp_mask[comp[:, 0], comp[:, 1], comp[:, 2]] = True
        anchored = bool((comp_mask & anchor).any())
        keep_small = int(min_component_tokens) > 0 and size >= int(min_component_tokens)
        keep_largest = bool(keep_largest_if_no_anchor) and size == largest
        if anchored or keep_small or keep_largest:
            keep[comp[:, 0], comp[:, 1], comp[:, 2]] = True
            anchored_components += int(anchored)
            small_kept_components += int((not anchored) and keep_small)
        else:
            removed_components += 1
            removed_tokens += size
    tokens[occ & ~keep] = 0
    total_occ = int(occ.sum())
    cleaned_occ = tokens >= 4
    return tokens, {
        "fine_components_before": float(len(comps)),
        "fine_components_removed": float(removed_components),
        "fine_anchored_components": float(anchored_components),
        "fine_large_unanchored_components_kept": float(small_kept_components),
        "fine_occupied_tokens_before": float(total_occ),
        "fine_occupied_tokens_after": float(cleaned_occ.sum()),
        "fine_removed_occupied_tokens": float(removed_tokens),
        "fine_removed_occupied_token_ratio": float(removed_tokens / max(1, total_occ)),
    }


def clean_tokens(
    coarse_tokens: np.ndarray,
    fine_tokens: np.ndarray,
    anchor_mode: str,
    anchor_dilate: int,
    min_component_tokens: int,
    keep_largest_if_no_anchor: bool,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    if coarse_tokens.shape[0] != fine_tokens.shape[0]:
        raise ValueError(f"coarse/fine count mismatch: {coarse_tokens.shape[0]} vs {fine_tokens.shape[0]}")
    anchors = coarse_anchor_to_fine(coarse_tokens, int(fine_tokens.shape[-1]), str(anchor_mode), int(anchor_dilate))
    cleaned: list[np.ndarray] = []
    edits: list[dict[str, float]] = []
    for idx in range(int(fine_tokens.shape[0])):
        row, edit = clean_one(
            fine_tokens[idx],
            anchors[idx],
            int(min_component_tokens),
            bool(keep_largest_if_no_anchor),
        )
        cleaned.append(row)
        edits.append(edit)
    return np.stack(cleaned, axis=0).astype(np.int16, copy=False), edits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Remove unanchored 16^3 role-token fragments using the generated 8^3 coarse scaffold as anchor.")
    parser.add_argument("sample_dir", type=Path, help="Directory containing coarse_tokens.npz, tokens.npz, and summary.json.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--anchor-mode", choices=["all", "largest"], default="all")
    parser.add_argument("--anchor-dilate", type=int, default=1)
    parser.add_argument("--min-component-tokens", type=int, default=0, help="Keep unanchored fine components with at least this many 16^3 tokens.")
    parser.add_argument("--no-keep-largest-if-no-anchor", dest="keep_largest_if_no_anchor", action="store_false")
    parser.set_defaults(keep_largest_if_no_anchor=True)
    parser.add_argument("--render-count", type=int, default=16)
    parser.add_argument("--panel", type=int, default=640)
    parser.add_argument("--thumb-width", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    sample_dir = Path(args.sample_dir)
    coarse_tokens = load_tokens(sample_dir / "coarse_tokens.npz")
    fine_tokens = load_tokens(sample_dir / "tokens.npz")
    source_summary = load_summary(sample_dir / "summary.json")
    style = str(source_summary.get("style") or source_summary.get("args", {}).get("style") or "unknown")
    cleaned_tokens, edits = clean_tokens(
        coarse_tokens,
        fine_tokens,
        str(args.anchor_mode),
        int(args.anchor_dilate),
        int(args.min_component_tokens),
        bool(args.keep_largest_if_no_anchor),
    )
    roles = tokens_to_roles(cleaned_tokens, int(args.patch_size))
    dense = roles_to_dense(roles)
    rows = evaluate_samples(cleaned_tokens, roles, dense, style)
    for idx, row in enumerate(rows):
        row.update(edits[idx])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "samples.npz", dense=dense)
    np.savez_compressed(args.output_dir / "roles.npz", roles=roles)
    np.savez_compressed(args.output_dir / "tokens.npz", tokens=cleaned_tokens)
    np.savez_compressed(args.output_dir / "coarse_tokens.npz", tokens=coarse_tokens)
    report = {
        "variant": "role_token_anchor_cleaned",
        "source_dir": str(sample_dir),
        "count": int(dense.shape[0]),
        "style": style,
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "average": average_numeric(rows),
        "samples": rows,
        "source_average": source_summary.get("average") if isinstance(source_summary, dict) else None,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    image_paths: list[Path] = []
    for idx in range(min(int(args.render_count), int(dense.shape[0]))):
        path = args.output_dir / f"role_sample_{idx:03d}.png"
        render_role_sample(roles[idx], dense[idx], rows[idx], path, int(args.panel), int(args.seed) + idx)
        image_paths.append(path)
    make_contact_sheet(image_paths, args.output_dir / "contact_sheet.png", thumb_width=int(args.thumb_width))
    print(json.dumps({"output_dir": str(args.output_dir), "count": int(dense.shape[0]), "average": report["average"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
