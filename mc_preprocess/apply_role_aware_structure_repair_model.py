from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .annotate_structure_roles import ROLE_ID, ROLE_NAMES, render_role_sample, role_metrics as scaffold_role_metrics
from .evaluate_structure_quality import evaluate_set, extra_structure_quality_metrics
from .repair_generated_structures import load_colors, load_dense, load_summary, make_contact_sheet, render_sample_light
from .structure_metrics import average_numeric, component_metrics, postprocess_occupancy_mask, structure_metrics
from .train_role_aware_structure_repair_model import RoleAwareStructureRepairUNet
from .train_structure_repair_model import build_repair_features


def checkpoint_args(checkpoint: dict[str, Any]) -> dict[str, Any]:
    args = checkpoint.get("args") or {}
    if not isinstance(args, dict):
        raise ValueError("checkpoint args must be a dict")
    return args


def load_model(path: Path, device: torch.device) -> tuple[RoleAwareStructureRepairUNet, dict[str, Any], list[str]]:
    checkpoint = torch.load(path, map_location="cpu")
    args = checkpoint_args(checkpoint)
    role_names = list(checkpoint.get("role_names") or ROLE_NAMES)
    input_channels = 4 + (3 if bool(args.get("coord_channels", True)) else 0)
    model = RoleAwareStructureRepairUNet(input_channels, int(args.get("base_channels", 24)), len(role_names)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, args, role_names


def mode_material_value(dense: np.ndarray, mask: np.ndarray) -> int:
    values = dense[mask]
    values = values[values > 0]
    if values.size == 0:
        return 1
    counts = np.bincount(values.astype(np.int64, copy=False))
    return int(counts.argmax())


def role_prob(role_prob: np.ndarray, name: str) -> np.ndarray:
    return role_prob[int(ROLE_ID[name])]


def apply_one(
    dense: np.ndarray,
    model: RoleAwareStructureRepairUNet,
    model_args: dict[str, Any],
    device: torch.device,
    threshold: float,
    max_add_ratio: float,
    max_remove_ratio: float,
    keep_original_materials: bool,
    preserve_openings: bool,
    opening_prob_threshold: float,
    fill_damage_gaps: bool,
    damage_prob_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    original = np.asarray(dense, dtype=np.int16)
    occ = original != 0
    if not bool(occ.any()):
        empty_roles = np.zeros_like(original, dtype=np.uint8)
        return original.copy(), empty_roles, empty_roles.copy(), {"added_voxels": 0.0, "removed_voxels": 0.0}

    features = build_repair_features(
        occ,
        coord_channels=bool(model_args.get("coord_channels", True)),
        close_iters=int(model_args.get("close_hint_iters", 1)),
    )
    close_hint = features[3] > 0.5
    x = torch.from_numpy(features[None, ...]).to(device)
    with torch.no_grad():
        occ_logits, role_logits = model(x)
        occ_prob = occ_logits.sigmoid().squeeze(0).squeeze(0).detach().cpu().numpy()
        role_probs = torch.softmax(role_logits, dim=1).squeeze(0).detach().cpu().numpy()

    role_ids = role_probs.argmax(axis=0).astype(np.uint8, copy=False)
    pred = occ_prob >= float(threshold)
    add_mask = pred & ~occ
    remove_mask = occ & ~pred

    if preserve_openings:
        opening = role_prob(role_probs, "opening_air") >= float(opening_prob_threshold)
        add_mask &= ~opening
    if fill_damage_gaps:
        damage_gap = role_prob(role_probs, "damage_gap_air") >= float(damage_prob_threshold)
        add_mask |= damage_gap & close_hint & ~occ

    original_count = int(occ.sum())
    max_add = int(round(float(max_add_ratio) * max(1, original_count)))
    max_remove = int(round(float(max_remove_ratio) * max(1, original_count)))
    if add_mask.sum() > max_add:
        add_scores = occ_prob[add_mask]
        cutoff = np.partition(add_scores, -max_add)[-max_add] if max_add > 0 else 2.0
        add_mask &= occ_prob >= float(cutoff)
    if remove_mask.sum() > max_remove:
        remove_scores = 1.0 - occ_prob[remove_mask]
        cutoff = np.partition(remove_scores, -max_remove)[-max_remove] if max_remove > 0 else 2.0
        remove_mask &= (1.0 - occ_prob) >= float(cutoff)

    repaired = occ.copy()
    repaired[add_mask] = True
    repaired[remove_mask] = False
    repaired = postprocess_occupancy_mask(repaired, keep_components_count=1, min_component_voxels=64, fill_voids_voxels=32, close_iters=0)

    out = np.zeros_like(original)
    kept = repaired & occ
    out[kept] = original[kept] if keep_original_materials else mode_material_value(original, occ)
    fill_value = mode_material_value(original, occ)
    out[repaired & ~occ] = fill_value

    final_roles = role_ids.copy()
    final_roles[~repaired] = int(ROLE_ID["exterior_air"])
    role_air_on_added = repaired & (final_roles < int(ROLE_ID["body_core"]))
    final_roles[role_air_on_added] = int(ROLE_ID["body_core"])

    diagnostic_roles = final_roles.copy()
    opening_air = (~repaired) & (role_prob(role_probs, "opening_air") >= float(opening_prob_threshold))
    damage_air = (~repaired) & (role_prob(role_probs, "damage_gap_air") >= float(damage_prob_threshold))
    diagnostic_roles[opening_air] = int(ROLE_ID["opening_air"])
    diagnostic_roles[damage_air] = int(ROLE_ID["damage_gap_air"])

    return out, final_roles.astype(np.uint8, copy=False), diagnostic_roles.astype(np.uint8, copy=False), {
        "added_voxels": float(add_mask.sum()),
        "removed_voxels": float(remove_mask.sum()),
        "add_ratio": float(add_mask.sum() / max(1, original_count)),
        "remove_ratio": float(remove_mask.sum() / max(1, original_count)),
        "predicted_opening_air_voxels": float(opening_air.sum()),
        "predicted_damage_gap_air_voxels": float(damage_air.sum()),
    }


def summarize(name: str, dense_rows: np.ndarray, role_rows: np.ndarray, edit_rows: list[dict[str, float]]) -> dict[str, Any]:
    rows = []
    for idx, dense in enumerate(dense_rows):
        mask = dense != 0
        row = {
            "sample_index": idx,
            "material_unique": int(len(np.unique(dense[mask]))) if bool(mask.any()) else 0,
            **component_metrics(mask),
            **structure_metrics(mask),
            **extra_structure_quality_metrics(mask),
            **scaffold_role_metrics(role_rows[idx], dense, idx),
        }
        if idx < len(edit_rows):
            row.update(edit_rows[idx])
        rows.append(row)
    return {"variant": name, "count": int(len(rows)), "samples": rows, "average": average_numeric(rows)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply a role-aware structure repair model to generated dense samples.")
    parser.add_argument("samples_npz", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", default="role_aware_repair")
    parser.add_argument("--factorized-dir", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-add-ratio", type=float, default=0.08)
    parser.add_argument("--max-remove-ratio", type=float, default=0.03)
    parser.add_argument("--replace-materials", action="store_true")
    parser.add_argument("--preserve-openings", action="store_true", default=True)
    parser.add_argument("--no-preserve-openings", dest="preserve_openings", action="store_false")
    parser.add_argument("--opening-prob-threshold", type=float, default=0.35)
    parser.add_argument("--fill-damage-gaps", action="store_true", default=True)
    parser.add_argument("--no-fill-damage-gaps", dest="fill_damage_gaps", action="store_false")
    parser.add_argument("--damage-prob-threshold", type=float, default=0.35)
    parser.add_argument("--preview-count", type=int, default=8)
    parser.add_argument("--panel", type=int, default=280)
    parser.add_argument("--role-panel", type=int, default=640)
    parser.add_argument("--thumb-width", type=int, default=520)
    parser.add_argument("--role-thumb-width", type=int, default=980)
    parser.add_argument("--max-points", type=int, default=140_000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, model_args, role_names = load_model(args.checkpoint, device)
    dense = load_dense(args.samples_npz)
    source_summary = load_summary(args.summary)

    repaired_rows: list[np.ndarray] = []
    role_rows: list[np.ndarray] = []
    diagnostic_role_rows: list[np.ndarray] = []
    edit_rows: list[dict[str, float]] = []
    for row in dense:
        repaired, roles, diagnostic_roles, edit = apply_one(
            row,
            model,
            model_args,
            device,
            float(args.threshold),
            float(args.max_add_ratio),
            float(args.max_remove_ratio),
            keep_original_materials=not bool(args.replace_materials),
            preserve_openings=bool(args.preserve_openings),
            opening_prob_threshold=float(args.opening_prob_threshold),
            fill_damage_gaps=bool(args.fill_damage_gaps),
            damage_prob_threshold=float(args.damage_prob_threshold),
        )
        repaired_rows.append(repaired)
        role_rows.append(roles)
        diagnostic_role_rows.append(diagnostic_roles)
        edit_rows.append(edit)
    repaired_np = np.stack(repaired_rows, axis=0).astype(np.int16, copy=False)
    roles_np = np.stack(role_rows, axis=0).astype(np.uint8, copy=False)
    diagnostic_roles_np = np.stack(diagnostic_role_rows, axis=0).astype(np.uint8, copy=False)

    out_dir = args.output_dir / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "samples.npz", dense=repaired_np)
    np.savez_compressed(out_dir / "predicted_roles.npz", roles=roles_np)
    np.savez_compressed(out_dir / "diagnostic_roles.npz", roles=diagnostic_roles_np)
    report = summarize(args.variant, repaired_np, roles_np, edit_rows)
    payload = {
        "source_samples_npz": str(args.samples_npz),
        "source_summary": str(args.summary) if args.summary else None,
        "source_average": source_summary.get("average") if isinstance(source_summary, dict) else None,
        "checkpoint": str(args.checkpoint),
        "threshold": float(args.threshold),
        "max_add_ratio": float(args.max_add_ratio),
        "max_remove_ratio": float(args.max_remove_ratio),
        "preserve_openings": bool(args.preserve_openings),
        "fill_damage_gaps": bool(args.fill_damage_gaps),
        "role_names": role_names,
        "model_args": model_args,
        **report,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    colors_table, _vocab_entries = load_colors(args.factorized_dir, int(repaired_np.max()) if repaired_np.size else 0)
    image_paths = []
    role_image_paths = []
    for idx, row in enumerate(repaired_np[: int(args.preview_count)]):
        out_path = out_dir / f"sample_{idx:03d}.png"
        render_sample_light(row, colors_table, report["samples"][idx], out_path, int(args.panel), int(args.max_points), int(args.seed) + idx)
        image_paths.append(out_path)
        role_path = out_dir / f"predicted_role_sample_{idx:03d}.png"
        render_role_sample(row, diagnostic_roles_np[idx], report["samples"][idx], role_path, int(args.role_panel))
        role_image_paths.append(role_path)
    make_contact_sheet(image_paths, out_dir / "contact_sheet.png", thumb_width=int(args.thumb_width))
    make_contact_sheet(role_image_paths, out_dir / "predicted_role_contact_sheet.png", thumb_width=int(args.role_thumb_width))
    quality_dir = out_dir / "structure_quality"
    evaluate_set(args.variant, out_dir / "samples.npz", out_dir / "summary.json", quality_dir, int(args.preview_count), 460, int(args.seed) + 10_000)
    summary_row = {"variant": args.variant, **report["average"], "quality_dir": str(quality_dir / args.variant)}
    (args.output_dir / "summary_all.json").write_text(json.dumps([summary_row], ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "summary": summary_row}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
