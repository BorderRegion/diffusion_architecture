from __future__ import annotations

import argparse
import json
import random
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def unpack_bool_grid(bits: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    size = int(np.prod(shape))
    flat = np.unpackbits(bits.astype(np.uint8, copy=False), bitorder="little")[:size]
    return flat.astype(np.float32, copy=False).reshape(shape)


class NpzShardCache:
    def __init__(self, capacity: int):
        self.capacity = max(0, int(capacity))
        self.cache: OrderedDict[Path, dict[str, np.ndarray]] = OrderedDict()

    def get(self, path: Path) -> dict[str, np.ndarray]:
        if self.capacity <= 0:
            return self.load(path)
        if path in self.cache:
            value = self.cache.pop(path)
            self.cache[path] = value
            return value
        value = self.load(path)
        self.cache[path] = value
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return value

    @staticmethod
    def load(path: Path) -> dict[str, np.ndarray]:
        arrays = np.load(path, allow_pickle=False)
        try:
            return {key: arrays[key].copy() for key in arrays.files}
        finally:
            arrays.close()


_WORKER_CACHE: NpzShardCache | None = None


class FactorizedOccupancyDataset(Dataset):
    def __init__(
        self,
        factorized_dir: Path,
        split: str,
        cache_shards: int = 2,
        limit: int = 0,
        use_downsample_factor: int = 0,
    ):
        self.factorized_dir = factorized_dir
        self.split = split
        self.cache_shards = int(cache_shards)
        self.use_downsample_factor = int(use_downsample_factor)
        self.summary = json.loads((factorized_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
        self.patch_size = int(self.summary["patch_size"])
        self.material_vocab_actual = int(self.summary["material_vocab_actual"])
        if self.use_downsample_factor:
            if self.patch_size % self.use_downsample_factor != 0:
                raise ValueError(
                    f"patch_size={self.patch_size} is not divisible by downsample factor {self.use_downsample_factor}"
                )
            if self.use_downsample_factor not in [int(v) for v in self.summary.get("downsample_factors", [])]:
                raise ValueError(f"downsample factor f{self.use_downsample_factor} is not present in factorized export")
            self.grid_size = self.patch_size // self.use_downsample_factor
        else:
            self.grid_size = self.patch_size

        rows = [row for row in read_jsonl(factorized_dir / "shard_manifest.jsonl") if row.get("split") == split]
        samples: list[tuple[str, int]] = []
        for row in rows:
            for idx in range(int(row["patches"])):
                samples.append((str(row["shard"]), idx))
        if limit and limit > 0:
            samples = samples[:limit]
        if not samples:
            raise ValueError(f"no factorized samples found for split={split!r}")
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        global _WORKER_CACHE
        if _WORKER_CACHE is None or _WORKER_CACHE.capacity != self.cache_shards:
            _WORKER_CACHE = NpzShardCache(self.cache_shards)
        shard_rel, local_idx = self.samples[index]
        arrays = _WORKER_CACHE.get(self.factorized_dir / shard_rel)
        if self.use_downsample_factor:
            key = f"occupancy_f{self.use_downsample_factor}_bits_{local_idx}"
            shape = (self.grid_size, self.grid_size, self.grid_size)
        else:
            key = f"occupancy_bits_{local_idx}"
            shape = (self.patch_size, self.patch_size, self.patch_size)
        occupancy = unpack_bool_grid(arrays[key], shape)
        return {"occupancy": torch.from_numpy(occupancy).unsqueeze(0)}


class TinyOccupancyNet(nn.Module):
    def __init__(self, channels: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(1, channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, channels),
            nn.SiLU(),
            nn.Conv3d(channels, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_loader(dataset: Dataset, batch_size: int, workers: int, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": True,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": True,
        "generator": generator,
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-test factorized occupancy loading and one tiny training loop.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cache-shards", type=int, default=2)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--downsample-factor", type=int, default=8, help="Use occupancy_fK_bits. Set 0 for full grid.")
    parser.add_argument("--channels", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = FactorizedOccupancyDataset(
        args.factorized_dir,
        split=args.split,
        cache_shards=args.cache_shards,
        limit=args.limit,
        use_downsample_factor=args.downsample_factor,
    )
    loader = make_loader(dataset, args.batch_size, args.workers, args.seed)
    model = TinyOccupancyNet(args.channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    start = time.perf_counter()
    rows: list[dict[str, Any]] = []
    iterator = iter(loader)
    for step in range(1, int(args.steps) + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        target = batch["occupancy"].to(device, non_blocking=True)
        logits = model(target)
        loss = F.binary_cross_entropy_with_logits(logits, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            pred = logits.sigmoid().ge(0.5)
            truth = target.ge(0.5)
            inter = (pred & truth).sum().float()
            union = (pred | truth).sum().float().clamp_min(1.0)
            row = {
                "step": step,
                "loss": float(loss.detach().cpu().item()),
                "occupancy_iou": float((inter / union).detach().cpu().item()),
                "target_fill": float(target.mean().detach().cpu().item()),
            }
            rows.append(row)
            print(json.dumps({"event": "step", **row}, ensure_ascii=False, sort_keys=True), flush=True)

    elapsed = time.perf_counter() - start
    result = {
        "status": "passed",
        "factorized_dir": str(args.factorized_dir),
        "split": args.split,
        "patch_size": dataset.patch_size,
        "grid_size": dataset.grid_size,
        "downsample_factor": int(args.downsample_factor),
        "samples": len(dataset),
        "batch_size": int(args.batch_size),
        "steps": int(args.steps),
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "elapsed_seconds": elapsed,
        "steps_per_second": int(args.steps) / max(elapsed, 1e-9),
        "final_loss": rows[-1]["loss"] if rows else None,
        "final_occupancy_iou": rows[-1]["occupancy_iou"] if rows else None,
        "model_parameters": sum(p.numel() for p in model.parameters()),
    }
    output = args.output or (args.factorized_dir / "reports" / "smoke_factorized_training.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "done", **result}, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
