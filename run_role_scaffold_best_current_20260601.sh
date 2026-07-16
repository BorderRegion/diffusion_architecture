#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/mc_preprocess_project

PY=/root/miniconda3/bin/python
BASE=/root/autodl-tmp/mc_build_data/v100/generated_detail_pool_mask15_house_20260601/repair_compare/repair_strong
OUT=/root/autodl-tmp/mc_build_data/v100/generated_detail_pool_mask15_house_20260601/repair_compare/repair_strong_role_scaffold_v1

"$PY" -m py_compile mc_preprocess/annotate_structure_roles.py
rm -rf "$OUT"
"$PY" -m mc_preprocess.annotate_structure_roles \
  "$BASE/samples.npz" \
  --output-dir "$OUT" \
  --roof-depth 2 \
  --base-depth 2 \
  --support-min-height 6 \
  --render-count 16 \
  --panel 780 \
  --thumb-width 1180

"$PY" - <<'PY'
import json
from pathlib import Path

out = Path("/root/autodl-tmp/mc_build_data/v100/generated_detail_pool_mask15_house_20260601/repair_compare/repair_strong_role_scaffold_v1")
data = json.loads((out / "summary.json").read_text(encoding="utf-8"))
avg = data["average"]
keys = [
    "occupied_role_wall_ratio",
    "occupied_role_roof_ratio",
    "occupied_role_roof_edge_ratio",
    "occupied_role_overhang_ratio",
    "occupied_role_support_ratio",
    "occupied_role_trim_surface_ratio",
    "occupied_role_entropy",
    "architectural_role_ratio",
    "role_damage_gap_air_voxels",
    "role_opening_air_voxels",
    "wall_roof_balance",
]
print(json.dumps({key: avg.get(key) for key in keys}, ensure_ascii=False, sort_keys=True))
PY
