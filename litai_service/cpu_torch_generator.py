from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mc_preprocess.sample_factorized_layout_masked_token_pipeline import (
    load_layout_masked_token_prior,
    sample_tokens,
)
from mc_preprocess.sample_factorized_pipeline import load_refiner, refiner_logits
from mc_preprocess.train_factorized_token_transformer_prior import (
    block_tokens_to_grid,
    manual_condition_ids,
    manual_continuous_condition_values,
)


SMALL_TARGET = {
    "fill_bucket": "2_5pct",
    "fill_ratio": 0.0303,
    "component_count": 8.48,
    "largest_component_ratio": 0.98943,
    "bbox_fill_ratio": 0.23669,
    "hvoid_ratio": 0.51765,
    "surface_ratio": 0.87583,
    "interior_ratio": 0.12417,
}

LARGE_TARGET = {
    "fill_bucket": "5_10pct",
    "fill_ratio": 0.0639,
    "component_count": 4.68,
    "largest_component_ratio": 0.9934,
    "bbox_fill_ratio": 0.2939,
    "hvoid_ratio": 0.4577,
    "surface_ratio": 0.7600,
    "interior_ratio": 0.2400,
}


class CpuTorchGenerator:
    def __init__(
        self,
        prior_checkpoint: Path,
        refiner_checkpoint: Path,
        templates_path: Path,
        *,
        threads: int = 2,
        sample_steps: int = 24,
        candidate_count: int = 1,
        temperature: float = 0.75,
        top_k: int = 40,
        top_p: float = 0.9,
        guidance_scale: float = 1.10,
        threshold_f1: float = 0.50,
    ):
        prior_checkpoint = Path(prior_checkpoint)
        refiner_checkpoint = Path(refiner_checkpoint)
        templates_path = Path(templates_path)
        torch.set_num_threads(max(1, int(threads)))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        self.device = torch.device("cpu")
        self.sample_steps = int(sample_steps)
        self.candidate_count = max(1, int(candidate_count))
        self.temperature = float(temperature)
        self.top_k = int(top_k)
        self.top_p = float(top_p)
        self.guidance_scale = float(guidance_scale)
        self.threshold_f1 = float(threshold_f1)
        self.prior, self.prior_args = load_layout_masked_token_prior(prior_checkpoint, self.device)
        self.refiner = load_refiner(refiner_checkpoint, 2, 1, 64, self.device)
        self.templates = np.load(templates_path)
        self.coord_cache: dict[int, torch.Tensor] = {}

        self.condition_mode = str(self.prior_args.get("condition_mode", "structure_continuous"))
        self.condition_sizes = [int(v) for v in self.prior_args.get("condition_sizes", [])]
        self.has_null_condition = bool(self.prior_args.get("null_condition", True))

    @torch.no_grad()
    def generate_dense(self, size: str, seed: int) -> np.ndarray:
        target = LARGE_TARGET if str(size).lower() in {"large", "big", "5_10", "5-10"} else SMALL_TARGET
        prefix = "large" if target is LARGE_TARGET else "small"
        rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
        template_indices = rng.integers(0, self.templates[f"{prefix}_layouts"].shape[0], size=self.candidate_count)
        layout_np = self.templates[f"{prefix}_layouts"][template_indices].astype(np.int64, copy=False)
        hist_np = self.templates[f"{prefix}_bitcount_histograms"][template_indices].astype(np.float32, copy=False)
        layout = torch.from_numpy(layout_np).to(device=self.device, dtype=torch.long)
        bitcount_hists = torch.from_numpy(hist_np).to(device=self.device, dtype=torch.float32)

        ids = manual_condition_ids(
            self.condition_mode,
            target["fill_bucket"],
            "whole_padded",
            "medium",
            "tall",
        )
        condition = torch.tensor(ids, dtype=torch.long, device=self.device).unsqueeze(0).expand(self.candidate_count, -1)
        null_condition = self._null_condition_like(condition)
        values = manual_continuous_condition_values(
            self.condition_mode,
            fill_ratio=target["fill_ratio"],
            component_count=target["component_count"],
            largest_component_ratio=target["largest_component_ratio"],
            bbox_fill_ratio=target["bbox_fill_ratio"],
            hvoid_ratio=target["hvoid_ratio"],
            surface_ratio=target["surface_ratio"],
            interior_ratio=target["interior_ratio"],
        )
        condition_values = torch.tensor(values, dtype=torch.float32, device=self.device).unsqueeze(0).expand(
            self.candidate_count, -1
        )
        null_values = torch.zeros_like(condition_values)

        torch.manual_seed(int(seed) & 0x7FFFFFFF)
        tokens = sample_tokens(
            self.prior,
            self.candidate_count,
            condition,
            layout,
            null_condition=null_condition,
            condition_values=condition_values,
            null_condition_values=null_values,
            steps=self.sample_steps,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            keep_schedule="cosine",
            target_token_bitcount_histograms=bitcount_hists,
            guidance_scale=self.guidance_scale,
            enforce_layout=True,
            macro_size=16,
        )
        token_np = tokens.detach().cpu().numpy()
        coarse_np = np.stack([block_tokens_to_grid(row, 32, 2) for row in token_np], axis=0).astype(np.float32)
        coarse = torch.from_numpy(coarse_np[:, None, :, :, :]).to(self.device)
        logits = refiner_logits(self.refiner, coarse, self.coord_cache, self.device)
        pred = (torch.sigmoid(logits) >= self.threshold_f1) & self._expand_budget_mask(coarse, logits.shape)
        dense = pred[:, 0].detach().cpu().numpy().astype(np.int16)
        scores = dense.reshape(dense.shape[0], -1).sum(axis=1)
        best = int(np.argmax(scores))
        return dense[best]

    def _null_condition_like(self, condition: torch.Tensor) -> torch.Tensor:
        if not self.has_null_condition:
            return condition
        out = condition.clone()
        for idx, size in enumerate(self.condition_sizes):
            out[:, idx] = int(size)
        return out

    @staticmethod
    def _expand_budget_mask(coarse: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
        mask = coarse.gt(0.5)
        target = int(target_shape[-1])
        scale = target // int(mask.shape[-1])
        return mask.repeat_interleave(scale, dim=-3).repeat_interleave(scale, dim=-2).repeat_interleave(scale, dim=-1)
