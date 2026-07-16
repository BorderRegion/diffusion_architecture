from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.adapters.minecraft import MinecraftPatchExportAdapter


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a source adapter into the unified LitAI data format.")
    parser.add_argument("--adapter", choices=["minecraft"], default="minecraft")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out", default=Path("manifests"), type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--limit", default=200, type=int)
    parser.add_argument("--seed", default=20260620, type=int)
    parser.add_argument("--allow-unverified-license", action="store_true")
    parser.add_argument("--license-ledger", default=Path("reports/license_ledger.csv"), type=Path)
    args = parser.parse_args(argv)

    adapter = MinecraftPatchExportAdapter(
        export_dir=args.dataset,
        out_dir=args.out,
        version=args.version,
        limit=args.limit,
        seed=args.seed,
        allow_unverified_license=args.allow_unverified_license,
        license_ledger_path=args.license_ledger,
    )
    result = adapter.prepare()
    print(json.dumps({
        "adapter": result.adapter,
        "manifest_path": str(result.manifest_path),
        "samples": result.samples,
        "rejected": result.rejected,
        "content_hash": result.content_hash,
        "license_ledger_path": str(result.license_ledger_path) if result.license_ledger_path else None,
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
