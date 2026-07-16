from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.pipeline.prepare_manifest import prepare_unified_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare a unified LitAI sample manifest from a Minecraft patch export.")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out", default=Path("manifests"), type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--limit", default=200, type=int)
    parser.add_argument("--seed", default=20260620, type=int)
    parser.add_argument("--train-ratio", default=0.8, type=float)
    parser.add_argument("--val-ratio", default=0.1, type=float)
    parser.add_argument("--allow-unverified-license", action="store_true")
    args = parser.parse_args(argv)
    manifest = prepare_unified_manifest(
        export_dir=args.dataset,
        out_dir=args.out,
        version=args.version,
        limit=args.limit,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        allow_unverified_license=args.allow_unverified_license,
    )
    print(json.dumps({
        "version": manifest["version"],
        "samples": len(manifest["samples"]),
        "rejected": len(manifest["rejected"]),
        "splits": manifest["splits"],
        "content_hash": manifest["content_hash"],
        "manifest": str(args.out / args.version / "manifest.json"),
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
