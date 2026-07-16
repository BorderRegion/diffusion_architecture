from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict

from PIL import Image, ImageDraw


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a compact gallery from generated sample folders.")
    parser.add_argument("sample_dirs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-dir", type=int, default=4)
    parser.add_argument("--thumb-width", type=int, default=420)
    args = parser.parse_args(argv)

    panels = []
    for sample_dir in args.sample_dirs:
        summary = load_json(sample_dir / "summary.json")
        samples = sorted(summary.get("samples", []), key=lambda row: float(row.get("quality_score", 0.0)), reverse=True)
        for row in samples[: args.per_dir]:
            img = Image.open(sample_dir / row["image"]).convert("RGB")
            ratio = args.thumb_width / img.width
            thumb = img.resize((args.thumb_width, int(img.height * ratio)))
            title = (
                f"{sample_dir.name} | q={float(row.get('quality_score', 0.0)):.3f} | "
                f"fill={float(row.get('fill_ratio', 0.0)):.3f} | "
                f"span={int(float(row.get('span_x', 0)))}x{int(float(row.get('span_y', 0)))}x{int(float(row.get('span_z', 0)))}"
            )
            panel = Image.new("RGB", (thumb.width, thumb.height + 28), (238, 238, 236))
            panel.paste(thumb, (0, 28))
            draw = ImageDraw.Draw(panel)
            draw.text((8, 7), title[:110], fill=(35, 35, 35))
            panels.append(panel)

    if not panels:
        raise ValueError("no panels found")
    cols = 4
    rows = math.ceil(len(panels) / cols)
    cell_w = max(panel.width for panel in panels)
    cell_h = max(panel.height for panel in panels)
    gallery = Image.new("RGB", (cell_w * cols, cell_h * rows), (226, 226, 224))
    for idx, panel in enumerate(panels):
        x = (idx % cols) * cell_w
        y = (idx // cols) * cell_h
        gallery.paste(panel, (x, y))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    gallery.save(args.output)
    print(json.dumps({"output": str(args.output), "panels": len(panels)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
