from __future__ import annotations

import argparse
import json
from pathlib import Path

from actions.dataset import iter_batches, load_token_jsonl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-test P6 token dataset batching.")
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("reports/p6_token_dataset_smoke.json"))
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=0)
    args = parser.parse_args(argv)

    rows = load_token_jsonl(args.tokens, limit=int(args.limit))
    batch_rows = []
    for idx, batch in enumerate(iter_batches(rows, batch_size=int(args.batch_size), max_length=int(args.max_length))):
        batch_rows.append(
            {
                "batch": idx,
                "tokens_shape": [int(v) for v in batch["tokens"].shape],
                "targets_shape": [int(v) for v in batch["targets"].shape],
                "attention_mask_shape": [int(v) for v in batch["attention_mask"].shape],
                "lengths": [int(v) for v in batch["lengths"].tolist()],
                "token_bytes": int(batch["tokens"].nbytes),
            }
        )
    payload = {
        "tokens": str(args.tokens),
        "rows_loaded": len(rows),
        "batch_size": int(args.batch_size),
        "max_length": int(args.max_length),
        "batches": batch_rows,
        "pass": bool(rows and batch_rows),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"pass": payload["pass"], "rows_loaded": len(rows), "batches": len(batch_rows)}, sort_keys=True))
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
