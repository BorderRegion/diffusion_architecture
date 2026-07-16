from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .train_role_token_masked_transformer import STYLE_ORDER, downsample_roles_weighted


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def load_manifest_by_index(path: Path) -> dict[int, dict[str, Any]]:
    if not path.exists():
        return {}
    rows: dict[int, dict[str, Any]] = {}
    for fallback_idx, row in enumerate(read_jsonl(path)):
        rows[int(row.get("sample_index", fallback_idx))] = dict(row)
    return rows


def resolve_count(row: dict[str, Any]) -> int:
    return int(row.get("count", row.get("patches", row.get("samples", 0))))


def process_shard(task: dict[str, Any]) -> dict[str, Any]:
    role_dir = Path(task["role_dir"])
    shard_row = dict(task["shard_row"])
    shard_rel = str(shard_row["shard"])
    token_size = int(task["token_size"])
    vocab_size = int(task["vocab_size"])
    arrays = np.load(role_dir / shard_rel, allow_pickle=False)
    try:
        roles = arrays["roles"].astype(np.int16, copy=True)
    finally:
        arrays.close()
    if roles.ndim != 4:
        raise ValueError(f"{shard_rel}: expected roles shape (N,D,H,W), got {roles.shape}")
    tokens = np.stack(
        [downsample_roles_weighted(row, token_size, vocab_size) for row in roles],
        axis=0,
    ).astype(np.int16, copy=False)
    return {
        "task_index": int(task["task_index"]),
        "source_shard": shard_rel,
        "tokens": tokens,
        "split": str(shard_row.get("split", "all")),
        "start_index": int(shard_row.get("start_index", task["fallback_start_index"])),
        "count": int(tokens.shape[0]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Precompute downsampled role-token shards from a role scaffold dataset.")
    parser.add_argument("role_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--token-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=max(1, min(os.cpu_count() or 2, 16)))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit-shards", type=int, default=0)
    args = parser.parse_args(argv)

    role_dir = Path(args.role_dir)
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"{output_dir} exists and is not empty; pass --overwrite")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((role_dir / "summary.json").read_text(encoding="utf-8"))
    role_names = list(summary.get("role_names") or [])
    if not role_names:
        raise ValueError(f"{role_dir}/summary.json has no role_names")
    shard_rows = list(read_jsonl(role_dir / "shard_manifest.jsonl"))
    if int(args.limit_shards) > 0:
        shard_rows = shard_rows[: int(args.limit_shards)]
    sample_meta = load_manifest_by_index(role_dir / "sample_manifest.jsonl")

    tasks: list[dict[str, Any]] = []
    running_index = 0
    for idx, shard_row in enumerate(shard_rows):
        count = resolve_count(shard_row)
        start_index = int(shard_row.get("start_index", running_index))
        tasks.append(
            {
                "task_index": idx,
                "role_dir": str(role_dir),
                "shard_row": shard_row,
                "fallback_start_index": start_index,
                "token_size": int(args.token_size),
                "vocab_size": len(role_names),
            }
        )
        running_index = max(running_index, start_index + count)

    workers = max(1, int(args.workers))
    results: dict[int, dict[str, Any]] = {}
    if workers == 1:
        for result in map(process_shard, tasks):
            results[int(result["task_index"])] = result
    else:
        with mp.Pool(processes=workers) as pool:
            for completed, result in enumerate(pool.imap_unordered(process_shard, tasks), start=1):
                results[int(result["task_index"])] = result
                if completed % 10 == 0 or completed == len(tasks):
                    print(f"token_shards={completed}/{len(tasks)}", flush=True)

    out_shards: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    style_counts: Counter[str] = Counter()
    token_counts = np.zeros((len(role_names),), dtype=np.int64)
    occupied_counts: list[int] = []
    for idx in range(len(tasks)):
        result = results[idx]
        out_rel = f"token_shards/tokens_{idx:06d}.npz"
        (output_dir / "token_shards").mkdir(parents=True, exist_ok=True)
        tokens = result["tokens"].astype(np.int16, copy=False)
        np.savez_compressed(output_dir / out_rel, tokens=tokens)
        start_index = int(result["start_index"])
        count = int(result["count"])
        out_shards.append(
            {
                "shard": out_rel,
                "source_shard": str(result["source_shard"]),
                "split": str(result["split"]),
                "start_index": start_index,
                "count": count,
                "shape": list(tokens.shape),
            }
        )
        flat = tokens.reshape(-1)
        token_counts += np.bincount(flat.astype(np.int64), minlength=len(role_names))[: len(role_names)]
        occupied_counts.extend((tokens.reshape(tokens.shape[0], -1) >= 4).sum(axis=1).astype(int).tolist())
        for local_idx in range(count):
            global_idx = start_index + local_idx
            meta = dict(sample_meta.get(global_idx, {}))
            style = str(meta.get("style") or "unknown")
            if style not in STYLE_ORDER:
                style = "unknown"
            sample_rows.append(
                {
                    **meta,
                    "sample_index": global_idx,
                    "local_index": local_idx,
                    "style": style,
                    "token_shard": out_rel,
                    "source_role_shard": str(result["source_shard"]),
                }
            )
            style_counts[style] += 1

    write_jsonl(output_dir / "shard_manifest.jsonl", out_shards)
    write_jsonl(output_dir / "sample_manifest.jsonl", sample_rows)
    total_tokens = int(token_counts.sum())
    summary_out = {
        "source_role_dir": str(role_dir),
        "token_size": int(args.token_size),
        "role_names": role_names,
        "count": len(sample_rows),
        "shards": len(out_shards),
        "style_counts": dict(style_counts),
        "token_counts": {role_names[idx]: int(count) for idx, count in enumerate(token_counts)},
        "token_ratios": {role_names[idx]: float(count / max(1, total_tokens)) for idx, count in enumerate(token_counts)},
        "average_occupied_tokens": float(sum(occupied_counts) / max(1, len(occupied_counts))),
        "occupied_token_ratio": float(sum(occupied_counts) / max(1, len(occupied_counts) * int(args.token_size) ** 3)),
        "workers": workers,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary_out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "count": len(sample_rows), "summary": summary_out}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
