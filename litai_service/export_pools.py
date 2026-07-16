from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from litai_service import DEFAULT_LARGE, DEFAULT_SMALL


def export_pool(label: str, source: Path, output_dir: Path) -> None:
    arrays = np.load(source)
    dense = arrays["dense"]
    output_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    for sample in dense:
        coords = np.argwhere(sample != 0).astype(int)
        samples.append([[int(x), int(y), int(z)] for x, y, z in coords])
    payload = {"label": label, "source": str(source), "size": [64, 64, 64], "samples": samples}
    out = output_dir / f"{label}.json.gz"
    with gzip.open(out, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
    print(f"{out} samples={len(samples)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Export selected LitAI NPZ pools to gzip JSON.")
    parser.add_argument("--output-dir", type=Path, default=Path("litai_service/pools"))
    parser.add_argument("--small-samples", type=Path, default=DEFAULT_SMALL)
    parser.add_argument("--large-samples", type=Path, default=DEFAULT_LARGE)
    args = parser.parse_args()
    export_pool("small", args.small_samples, args.output_dir)
    export_pool("large", args.large_samples, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
