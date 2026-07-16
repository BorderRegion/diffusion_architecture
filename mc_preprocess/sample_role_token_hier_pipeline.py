from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .preview_recon import make_contact_sheet
from .sample_role_token_masked_transformer import (
    evaluate_samples,
    generate_tokens as generate_coarse_tokens,
    load_checkpoint as load_coarse_checkpoint,
    render_role_sample,
    roles_to_dense,
    sample_from_logits,
    style_id,
    tokens_to_roles,
)
from .structure_metrics import average_numeric, connected_components
from .train_role_token_hier_refiner import RoleTokenHierRefiner
from .train_role_token_masked_transformer import STYLE_ORDER


def load_refiner_checkpoint(path: Path, device: torch.device) -> tuple[RoleTokenHierRefiner, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu")
    args = checkpoint.get("args") or {}
    role_names = list(checkpoint.get("role_names") or [])
    style_order = list(checkpoint.get("style_order") or STYLE_ORDER)
    state = checkpoint["model"]
    if not role_names:
        vocab_size = int(state["fine_embed.weight"].shape[0]) - 1
        role_names = [str(idx) for idx in range(vocab_size)]
    fine_size = int(state["x_pos"].shape[0])
    coarse_size = fine_size // 2
    channels = int(state["x_pos"].shape[1])
    model = RoleTokenHierRefiner(
        vocab_size=len(role_names),
        coarse_size=coarse_size,
        fine_size=fine_size,
        style_count=len(style_order),
        channels=int(args.get("channels", channels)),
        residual_blocks=int(args.get("residual_blocks", 2)),
        axial_blocks=int(args.get("axial_blocks", 3)),
        heads=int(args.get("heads", 5)),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, {
        "args": args,
        "role_names": role_names,
        "style_order": style_order,
        "checkpoint_step": int(checkpoint.get("step", 0)),
        "metrics": checkpoint.get("metrics") or {},
    }


def cosine_mask_ratio(step: int, steps: int, min_mask_ratio: float) -> float:
    progress = min(1.0, max(0.0, float(step + 1) / float(max(1, steps))))
    return max(float(min_mask_ratio), math.cos(progress * math.pi * 0.5))


def dilate_3d(mask: np.ndarray, iterations: int) -> np.ndarray:
    out = np.asarray(mask, dtype=bool).copy()
    for _ in range(max(0, int(iterations))):
        expanded = out.copy()
        expanded[1:, :, :] |= out[:-1, :, :]
        expanded[:-1, :, :] |= out[1:, :, :]
        expanded[:, 1:, :] |= out[:, :-1, :]
        expanded[:, :-1, :] |= out[:, 1:, :]
        expanded[:, :, 1:] |= out[:, :, :-1]
        expanded[:, :, :-1] |= out[:, :, 1:]
        out = expanded
    return out


def largest_component_mask(mask: np.ndarray) -> np.ndarray:
    comps = connected_components(np.asarray(mask, dtype=bool))
    if not comps:
        return np.zeros_like(mask, dtype=bool)
    comp = max(comps, key=lambda item: int(item.shape[0]))
    out = np.zeros_like(mask, dtype=bool)
    out[comp[:, 0], comp[:, 1], comp[:, 2]] = True
    return out


def coarse_support_to_fine(
    coarse_tokens: np.ndarray,
    fine_size: int,
    dilate: int,
    dilate_space: str = "coarse",
    anchor_mode: str = "all",
) -> np.ndarray:
    coarse = np.asarray(coarse_tokens)
    if coarse.ndim != 4:
        raise ValueError(f"expected coarse tokens shaped (N,D,H,W), got {coarse.shape}")
    factor = int(fine_size) // int(coarse.shape[-1])
    if factor <= 0 or int(fine_size) % int(coarse.shape[-1]) != 0:
        raise ValueError(f"cannot expand coarse size {coarse.shape[-1]} to fine size {fine_size}")
    support_rows = []
    for row in coarse:
        support = row >= 4
        if str(anchor_mode) == "largest":
            support = largest_component_mask(support)
        elif str(anchor_mode) != "all":
            raise ValueError(f"unknown support anchor mode: {anchor_mode!r}")
        if str(dilate_space) == "coarse":
            support = dilate_3d(support, int(dilate))
            fine = np.repeat(np.repeat(np.repeat(support, factor, axis=0), factor, axis=1), factor, axis=2)
        elif str(dilate_space) == "fine":
            fine = np.repeat(np.repeat(np.repeat(support, factor, axis=0), factor, axis=1), factor, axis=2)
            fine = dilate_3d(fine, int(dilate))
        else:
            raise ValueError(f"unknown support dilation space: {dilate_space!r}")
        support_rows.append(fine)
    return np.stack(support_rows, axis=0)


def coarse_token_metrics(tokens: np.ndarray) -> dict[str, float]:
    occ = np.asarray(tokens) >= 4
    comps = connected_components(occ)
    total = int(occ.sum())
    largest = max((int(comp.shape[0]) for comp in comps), default=0)
    return {
        "coarse_occupied_ratio": float(total / max(1, occ.size)),
        "coarse_component_count": float(len(comps)),
        "coarse_largest_component_ratio": float(largest / max(1, total)),
    }


def select_coarse_candidates(
    coarse_tokens: np.ndarray,
    count: int,
    max_components: float,
    min_lcr: float,
    min_occ_ratio: float,
    max_occ_ratio: float,
    target_components: float | None = None,
    target_occ_ratio: float | None = None,
) -> np.ndarray:
    rows: list[tuple[tuple[float, ...], int]] = []
    fallback: list[tuple[tuple[float, ...], int]] = []
    for idx, tokens in enumerate(coarse_tokens):
        metrics = coarse_token_metrics(tokens)
        components = float(metrics["coarse_component_count"])
        lcr = float(metrics["coarse_largest_component_ratio"])
        occ = float(metrics["coarse_occupied_ratio"])
        occ_penalty = max(0.0, float(min_occ_ratio) - occ) + max(0.0, occ - float(max_occ_ratio))
        if target_components is None:
            component_rank = max(0.0, components - 1.0)
        else:
            component_rank = abs(components - float(target_components))
        if target_occ_ratio is None:
            occ_rank = -occ
        else:
            occ_rank = abs(occ - float(target_occ_ratio))
        rank = (
            occ_penalty,
            component_rank,
            occ_rank,
            -lcr,
        )
        fallback.append((rank, idx))
        if (
            components <= float(max_components)
            and lcr >= float(min_lcr)
            and occ >= float(min_occ_ratio)
            and occ <= float(max_occ_ratio)
        ):
            rows.append((rank, idx))
    selected = rows if len(rows) >= int(count) else fallback
    selected.sort(key=lambda item: item[0])
    indices = [idx for _rank, idx in selected[: int(count)]]
    if len(indices) < int(count):
        raise ValueError(f"only {len(indices)} coarse candidates available for count={count}")
    return coarse_tokens[np.asarray(indices, dtype=np.int64)]


@torch.no_grad()
def refine_tokens(
    model: RoleTokenHierRefiner,
    coarse_tokens: np.ndarray,
    support_masks: np.ndarray | None,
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
    torch.manual_seed(int(seed))
    outputs: list[np.ndarray] = []
    sid = style_id(style, style_order)
    coarse_all = torch.from_numpy(coarse_tokens.astype(np.int64, copy=False))
    support_all = None
    if support_masks is not None:
        support_np = np.asarray(support_masks, dtype=bool)
        if support_np.shape != (coarse_tokens.shape[0], model.fine_size, model.fine_size, model.fine_size):
            raise ValueError(f"support mask shape {support_np.shape} does not match fine token shape")
        support_all = torch.from_numpy(support_np)
    for start in range(0, int(coarse_all.shape[0]), int(batch_size)):
        current = coarse_all[start : start + int(batch_size)].to(device, non_blocking=True).long()
        current_count = int(current.shape[0])
        tokens = torch.full(
            (current_count, model.fine_size, model.fine_size, model.fine_size),
            int(model.mask_token),
            dtype=torch.long,
            device=device,
        )
        mask = torch.ones_like(tokens, dtype=torch.bool)
        support = None
        if support_all is not None:
            support = support_all[start : start + int(batch_size)].to(device, non_blocking=True).bool()
            tokens = torch.where(support, tokens, torch.zeros_like(tokens))
            mask &= support
        cond = torch.full((current_count,), int(sid), dtype=torch.long, device=device)
        null = torch.full((current_count,), int(model.null_style_id), dtype=torch.long, device=device)
        for step in range(int(steps)):
            logits = model(current, tokens, cond)
            if float(cfg_scale) != 1.0:
                null_logits = model(current, tokens, null)
                logits = null_logits + float(cfg_scale) * (logits - null_logits)
            pred, conf = sample_from_logits(logits, float(temperature), int(top_k), float(top_p), bool(sample))
            if support is not None:
                pred = torch.where(support, pred, torch.zeros_like(pred))
            tokens = torch.where(mask, pred, tokens)
            if support is not None:
                tokens = torch.where(support, tokens, torch.zeros_like(tokens))
            if step == int(steps) - 1:
                mask.zero_()
                break
            next_ratio = cosine_mask_ratio(step, int(steps), float(min_mask_ratio))
            flat_conf = conf.view(current_count, -1)
            if support is not None:
                flat_support = support.view(current_count, -1)
                flat_conf = torch.where(flat_support, flat_conf, torch.ones_like(flat_conf) * 2.0)
                new_mask = torch.zeros_like(flat_conf, dtype=torch.bool)
                support_counts = flat_support.sum(dim=1)
                for row_idx in range(current_count):
                    available = int(support_counts[row_idx].detach().cpu().item())
                    if available <= 1:
                        continue
                    keep_mask_count = int(round(available * float(next_ratio)))
                    keep_mask_count = max(1, min(available - 1, keep_mask_count))
                    _, low_idx = torch.topk(flat_conf[row_idx], keep_mask_count, dim=0, largest=False)
                    new_mask[row_idx].scatter_(0, low_idx, True)
                new_mask &= flat_support
            else:
                keep_mask_count = int(round(tokens[0].numel() * float(next_ratio)))
                keep_mask_count = max(1, min(tokens[0].numel() - 1, keep_mask_count))
                _, low_idx = torch.topk(flat_conf, keep_mask_count, dim=1, largest=False)
                new_mask = torch.zeros_like(flat_conf, dtype=torch.bool)
                new_mask.scatter_(1, low_idx, True)
            tokens = tokens.view(current_count, -1)
            tokens[new_mask] = int(model.mask_token)
            tokens = tokens.view(current_count, model.fine_size, model.fine_size, model.fine_size)
            mask = new_mask.view_as(mask)
        outputs.append(tokens.detach().cpu().numpy().astype(np.int16, copy=False))
    return np.concatenate(outputs, axis=0)


def path_arg(value: Path) -> str:
    return str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample a coarse 8^3 role-token generator plus an 8^3->16^3 hierarchical refiner.")
    parser.add_argument("--coarse-checkpoint", type=Path, required=True)
    parser.add_argument("--refiner-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--style", choices=STYLE_ORDER, default="house")
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--coarse-steps", type=int, default=8)
    parser.add_argument("--refine-steps", type=int, default=12)
    parser.add_argument("--coarse-temperature", type=float, default=0.85)
    parser.add_argument("--refine-temperature", type=float, default=0.90)
    parser.add_argument("--coarse-top-k", type=int, default=6)
    parser.add_argument("--refine-top-k", type=int, default=8)
    parser.add_argument("--coarse-top-p", type=float, default=0.92)
    parser.add_argument("--refine-top-p", type=float, default=0.95)
    parser.add_argument("--coarse-cfg-scale", type=float, default=1.0)
    parser.add_argument("--refine-cfg-scale", type=float, default=1.2)
    parser.add_argument("--coarse-min-mask-ratio", type=float, default=0.0)
    parser.add_argument("--refine-min-mask-ratio", type=float, default=0.0)
    parser.add_argument("--lock-outside-coarse-support", action="store_true")
    parser.add_argument("--coarse-support-dilate", type=int, default=1)
    parser.add_argument("--support-dilate-space", choices=["coarse", "fine"], default="coarse")
    parser.add_argument("--support-anchor-mode", choices=["all", "largest"], default="all")
    parser.add_argument("--coarse-pool-multiplier", type=int, default=1)
    parser.add_argument("--coarse-select-max-components", type=float, default=4.0)
    parser.add_argument("--coarse-select-min-lcr", type=float, default=0.85)
    parser.add_argument("--coarse-select-min-occ-ratio", type=float, default=0.010)
    parser.add_argument("--coarse-select-max-occ-ratio", type=float, default=0.55)
    parser.add_argument("--coarse-select-target-components", type=float, default=None)
    parser.add_argument("--coarse-select-target-occ-ratio", type=float, default=None)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--render-count", type=int, default=16)
    parser.add_argument("--panel", type=int, default=640)
    parser.add_argument("--thumb-width", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    device = torch.device(args.device if torch.cuda.is_available() or str(args.device) == "cpu" else "cpu")
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    coarse_model, coarse_info = load_coarse_checkpoint(args.coarse_checkpoint, device)
    refiner, refiner_info = load_refiner_checkpoint(args.refiner_checkpoint, device)
    coarse_count = int(args.count) * max(1, int(args.coarse_pool_multiplier))
    coarse_tokens = generate_coarse_tokens(
        coarse_model,
        int(coarse_count),
        str(args.style),
        list(coarse_info["style_order"]),
        int(args.coarse_steps),
        float(args.coarse_temperature),
        int(args.coarse_top_k),
        float(args.coarse_top_p),
        float(args.coarse_cfg_scale),
        float(args.coarse_min_mask_ratio),
        bool(args.sample),
        int(args.seed),
        int(args.batch_size),
        device,
    )
    if int(coarse_count) > int(args.count):
        coarse_tokens = select_coarse_candidates(
            coarse_tokens,
            int(args.count),
            float(args.coarse_select_max_components),
            float(args.coarse_select_min_lcr),
            float(args.coarse_select_min_occ_ratio),
            float(args.coarse_select_max_occ_ratio),
            args.coarse_select_target_components,
            args.coarse_select_target_occ_ratio,
        )
    if coarse_tokens.shape[1:] != (refiner.coarse_size, refiner.coarse_size, refiner.coarse_size):
        raise ValueError(f"coarse tokens shape {coarse_tokens.shape[1:]} does not match refiner coarse size {refiner.coarse_size}")
    support_masks = None
    if bool(args.lock_outside_coarse_support):
        support_masks = coarse_support_to_fine(
            coarse_tokens,
            int(refiner.fine_size),
            int(args.coarse_support_dilate),
            str(args.support_dilate_space),
            str(args.support_anchor_mode),
        )
    fine_tokens = refine_tokens(
        refiner,
        coarse_tokens,
        support_masks,
        str(args.style),
        list(refiner_info["style_order"]),
        int(args.refine_steps),
        float(args.refine_temperature),
        int(args.refine_top_k),
        float(args.refine_top_p),
        float(args.refine_cfg_scale),
        float(args.refine_min_mask_ratio),
        bool(args.sample),
        int(args.seed) + 100000,
        int(args.batch_size),
        device,
    )
    roles = tokens_to_roles(fine_tokens, int(args.patch_size))
    dense = roles_to_dense(roles)
    rows = evaluate_samples(fine_tokens, roles, dense, str(args.style))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "samples.npz", dense=dense)
    np.savez_compressed(args.output_dir / "roles.npz", roles=roles)
    np.savez_compressed(args.output_dir / "coarse_tokens.npz", tokens=coarse_tokens)
    np.savez_compressed(args.output_dir / "tokens.npz", tokens=fine_tokens)
    report = {
        "variant": "role_token_hier_pipeline",
        "coarse_checkpoint": str(args.coarse_checkpoint),
        "refiner_checkpoint": str(args.refiner_checkpoint),
        "coarse_checkpoint_info": coarse_info,
        "refiner_checkpoint_info": refiner_info,
        "count": int(dense.shape[0]),
        "style": str(args.style),
        "args": {key: path_arg(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "coarse_average": {
            "token_occupied_ratio": float((coarse_tokens >= 4).mean()),
            "fine_support_ratio": float(support_masks.mean()) if support_masks is not None else None,
            "component_count": float(np.mean([coarse_token_metrics(row)["coarse_component_count"] for row in coarse_tokens])),
            "largest_component_ratio": float(np.mean([coarse_token_metrics(row)["coarse_largest_component_ratio"] for row in coarse_tokens])),
        },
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
