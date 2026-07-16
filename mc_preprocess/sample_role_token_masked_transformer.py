from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

from .annotate_structure_roles import ROLE_COLORS, ROLE_NAMES, annotate_roles, role_metrics
from .evaluate_structure_quality import sample_quality_metrics
from .preview_recon import make_contact_sheet
from .render_presentation_gallery import draw_solid_iso_panel
from .structure_metrics import average_numeric
from .train_role_token_masked_transformer import (
    STYLE_ORDER,
    RoleMaskedAxialTransformer,
)


ROLE_MATERIALS = {
    4: 5,
    5: 98,
    6: 1,
    7: 45,
    8: 109,
    9: 134,
    10: 17,
    11: 126,
}


def load_checkpoint(path: Path, device: torch.device) -> tuple[RoleMaskedAxialTransformer, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu")
    args = checkpoint.get("args") or {}
    role_names = list(checkpoint.get("role_names") or ROLE_NAMES)
    style_order = list(checkpoint.get("style_order") or STYLE_ORDER)
    model = RoleMaskedAxialTransformer(
        vocab_size=len(role_names),
        token_size=int(args.get("token_size", 16)),
        style_count=len(style_order),
        channels=int(args.get("channels", 192)),
        residual_blocks=int(args.get("residual_blocks", 2)),
        axial_blocks=int(args.get("axial_blocks", 4)),
        heads=int(args.get("heads", 4)),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, {"args": args, "role_names": role_names, "style_order": style_order, "checkpoint_step": int(checkpoint.get("step", 0))}


def style_id(style: str, style_order: list[str]) -> int:
    text = str(style or "unknown")
    return style_order.index(text) if text in style_order else style_order.index("unknown")


def top_k_top_p_filter(logits: torch.Tensor, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    filtered = logits.clone()
    if int(top_k) > 0 and int(top_k) < filtered.shape[-1]:
        values, _ = torch.topk(filtered, int(top_k), dim=-1)
        cutoff = values[..., -1, None]
        filtered = torch.where(filtered < cutoff, torch.full_like(filtered, -float("inf")), filtered)
    p = float(top_p)
    if 0.0 < p < 1.0:
        sorted_logits, sorted_idx = torch.sort(filtered, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative = probs.cumsum(dim=-1)
        remove = cumulative > p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -float("inf"))
        filtered = torch.full_like(filtered, -float("inf")).scatter(-1, sorted_idx, sorted_logits)
    return filtered


def sample_from_logits(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    do_sample: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    temp = max(1e-4, float(temperature))
    flat = logits.permute(0, 2, 3, 4, 1).contiguous()
    filtered = top_k_top_p_filter(flat / temp, int(top_k), float(top_p))
    probs = F.softmax(filtered, dim=-1)
    if bool(do_sample):
        pred = torch.multinomial(probs.view(-1, probs.shape[-1]), 1).view(*probs.shape[:-1])
    else:
        pred = probs.argmax(dim=-1)
    conf = probs.gather(-1, pred.unsqueeze(-1)).squeeze(-1)
    return pred.long(), conf.float()


def cosine_mask_ratio(step: int, steps: int, min_mask_ratio: float) -> float:
    progress = min(1.0, max(0.0, float(step + 1) / float(max(1, steps))))
    return max(float(min_mask_ratio), math.cos(progress * math.pi * 0.5))


@torch.no_grad()
def generate_tokens(
    model: RoleMaskedAxialTransformer,
    count: int,
    style: str,
    style_order: list[str],
    steps: int,
    temperature: float,
    top_k: int,
    top_p: float,
    cfg_scale: float,
    min_mask_ratio: float,
    sample: bool,
    seed: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    outputs: list[np.ndarray] = []
    sid = style_id(style, style_order)
    for start in range(0, int(count), int(batch_size)):
        current_count = min(int(batch_size), int(count) - start)
        tokens = torch.full(
            (current_count, model.token_size, model.token_size, model.token_size),
            int(model.mask_token),
            dtype=torch.long,
            device=device,
        )
        mask = torch.ones_like(tokens, dtype=torch.bool)
        cond = torch.full((current_count,), int(sid), dtype=torch.long, device=device)
        null = torch.full((current_count,), int(model.null_style_id), dtype=torch.long, device=device)
        for step in range(int(steps)):
            logits = model(tokens, cond)
            if float(cfg_scale) != 1.0:
                null_logits = model(tokens, null)
                logits = null_logits + float(cfg_scale) * (logits - null_logits)
            pred, conf = sample_from_logits(logits, float(temperature), int(top_k), float(top_p), bool(sample))
            tokens = torch.where(mask, pred, tokens)
            if step == int(steps) - 1:
                mask.zero_()
                break
            keep_mask_count = int(round(tokens[0].numel() * cosine_mask_ratio(step, int(steps), float(min_mask_ratio))))
            keep_mask_count = max(1, min(tokens[0].numel() - 1, keep_mask_count))
            flat_conf = conf.view(current_count, -1)
            _, low_idx = torch.topk(flat_conf, keep_mask_count, dim=1, largest=False)
            new_mask = torch.zeros_like(flat_conf, dtype=torch.bool)
            new_mask.scatter_(1, low_idx, True)
            tokens = tokens.view(current_count, -1)
            tokens[new_mask] = int(model.mask_token)
            tokens = tokens.view(current_count, model.token_size, model.token_size, model.token_size)
            mask = new_mask.view_as(mask)
        outputs.append(tokens.detach().cpu().numpy().astype(np.int16, copy=False))
    return np.concatenate(outputs, axis=0)


def tokens_to_roles(tokens: np.ndarray, patch_size: int) -> np.ndarray:
    factor = int(patch_size) // int(tokens.shape[-1])
    return np.repeat(np.repeat(np.repeat(tokens, factor, axis=1), factor, axis=2), factor, axis=3).astype(np.uint8, copy=False)


def roles_to_dense(roles: np.ndarray) -> np.ndarray:
    dense = np.zeros(roles.shape, dtype=np.int16)
    for role_id, material_id in ROLE_MATERIALS.items():
        dense[roles == int(role_id)] = int(material_id)
    return dense


def render_role_sample(roles: np.ndarray, dense: np.ndarray, row: dict[str, Any], path: Path, panel: int, seed: int) -> None:
    occ = dense != 0
    coords = np.argwhere(occ)
    if coords.size == 0:
        img = Image.new("RGB", (int(panel) * 2, int(panel)), (246, 246, 246))
        ImageDraw.Draw(img).text((12, 12), "empty", fill=(20, 20, 20))
        img.save(path)
        return
    role_vals = roles[occ]
    colors = ROLE_COLORS[np.clip(role_vals.astype(np.int16), 0, len(ROLE_COLORS) - 1)]
    _ = seed
    iso = draw_solid_iso_panel(occ, coords.astype(np.int16, copy=False), colors.astype(np.uint8, copy=False), (int(panel), int(panel)))
    text_panel = Image.new("RGB", (int(panel), int(panel)), (248, 249, 247))
    draw = ImageDraw.Draw(text_panel)
    lines = [
        f"style: {row.get('style')}",
        f"fill: {float(row.get('fill_ratio', 0.0)):.4f}",
        f"non-box: {float(row.get('non_box_score', 0.0)):.3f}",
        f"tower: {float(row.get('tower_score', 0.0)):.3f}",
        f"hole: {float(row.get('accidental_hole_score', 0.0)):.5f}",
        f"facade: {float(row.get('facade_hole_ratio', 0.0)):.5f}",
        f"arch: {float(row.get('architectural_role_ratio', 0.0)):.3f}",
        "roles:",
        "gray wall/core",
        "brown roof/edge",
        "orange overhang",
        "green support",
    ]
    y = 12
    for line in lines:
        draw.text((12, y), line, fill=(30, 34, 36))
        y += 22
    out = Image.new("RGB", (int(panel) * 2, int(panel)), (255, 255, 255))
    out.paste(iso, (0, 0))
    out.paste(text_panel, (int(panel), 0))
    out.save(path)


def evaluate_samples(tokens: np.ndarray, roles: np.ndarray, dense: np.ndarray, style: str) -> list[dict[str, Any]]:
    rows = []
    for idx, sample in enumerate(dense):
        quality = sample_quality_metrics(sample, idx)
        annotated = annotate_roles(sample)
        row = {
            **quality,
            **role_metrics(annotated, sample, idx),
            "style": str(style),
            "sample_index": idx,
            "token_occupied_ratio": float((tokens[idx] >= 4).mean()),
            "role_occupied_ratio": float((roles[idx] >= 4).mean()),
        }
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample a MaskGIT-style architectural role-token generator.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--style", choices=STYLE_ORDER, default="house")
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--cfg-scale", type=float, default=1.5)
    parser.add_argument("--min-mask-ratio", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--render-count", type=int, default=16)
    parser.add_argument("--panel", type=int, default=560)
    parser.add_argument("--thumb-width", type=int, default=900)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    device = torch.device(args.device if torch.cuda.is_available() or str(args.device) == "cpu" else "cpu")
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    model, info = load_checkpoint(args.checkpoint, device)
    tokens = generate_tokens(
        model,
        int(args.count),
        str(args.style),
        list(info["style_order"]),
        int(args.steps),
        float(args.temperature),
        int(args.top_k),
        float(args.top_p),
        float(args.cfg_scale),
        float(args.min_mask_ratio),
        bool(args.sample),
        int(args.seed),
        int(args.batch_size),
        device,
    )
    roles = tokens_to_roles(tokens, int(args.patch_size))
    dense = roles_to_dense(roles)
    rows = evaluate_samples(tokens, roles, dense, str(args.style))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "samples.npz", dense=dense)
    np.savez_compressed(args.output_dir / "roles.npz", roles=roles)
    np.savez_compressed(args.output_dir / "tokens.npz", tokens=tokens)
    report = {
        "variant": "role_token_masked_transformer",
        "checkpoint": str(args.checkpoint),
        "checkpoint_info": info,
        "count": int(dense.shape[0]),
        "style": str(args.style),
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "average": average_numeric(rows),
        "samples": rows,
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
