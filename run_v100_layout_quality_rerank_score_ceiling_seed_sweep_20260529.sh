#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/root/litai}"
PY="${PY:-/root/miniconda3/bin/python}"
ROOT="${ROOT:-/root/autodl-tmp/mc_build_data/v100}"
OUT_ROOT="${OUT_ROOT:-$ROOT/generated_policy_applied_2_5_v5_tool_nohard_quality_rerank_score_ceiling_seed_sweep_v1}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"

mkdir -p "$OUT_ROOT" "$LOG_DIR"
cd "$REPO"

run_selector() {
  local name="$1"
  local ceiling="$2"
  local penalty_weight="$3"
  local seed="$4"
  local out="$OUT_ROOT/$name"
  mkdir -p "$out"
  echo "[$(date -Is)] start $name ceiling=$ceiling sample_penalty_weight=$penalty_weight seed=$seed"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.select_decode_samples \
    --candidate "old_sparse_surface_lowthr/denoise_t0p2=$ROOT/generated_denoise_sparse25_surface_best_lowthr_eval_2_5_bitcount_data_v1/denoise_t0p2" \
    --candidate "edge_bitcount_seed6922/denoise_t0p26=$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6922_eval_v1/denoise_t0p26" \
    --candidate "edge_bitcount_seed6923/denoise_t0p32=$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6923_eval_v1/denoise_t0p32" \
    --candidate "edgebit_prior_nohard_pool/pool_denoise_t0p34=$ROOT/generated_sparse_surface_2_5_edgebit_prior_fresh_nohard_sweep_merged_v1/pool_denoise_t0p34" \
    --candidate "edgebit_qrerank_raw/pool_raw_qrerank=$ROOT/generated_sparse_surface_2_5_edgebit_quality_rerank_raw_merged_v1/pool_raw_qrerank" \
    --candidate "low_largest_joint/softgate_f0p5_t0p6=$ROOT/generated_joint_refiner_eval_2_5_bitcount_data_v1/softgate_f0p5_t0p6" \
    --required-groups old_sparse_surface_lowthr,edge_bitcount_seed6922,edge_bitcount_seed6923,edgebit_prior_nohard_pool,edgebit_qrerank_raw,low_largest_joint \
    --combo-size 6 --total-count 64 \
    --count-range old_sparse_surface_lowthr=4:4 \
    --count-range edge_bitcount_seed6922=18:18 \
    --count-range edge_bitcount_seed6923=8:8 \
    --count-range edgebit_prior_nohard_pool=0:24 \
    --count-range edgebit_qrerank_raw=0:24 \
    --count-range low_largest_joint=10:10 \
    --target fill_ratio=0.0303 \
    --target surface_ratio=0.87583 \
    --target interior_ratio=0.12417 \
    --target bbox_fill_ratio=0.23669 \
    --target height_envelope_void_ratio=0.51765 \
    --target component_count=8.48 \
    --target largest_component_ratio=0.98943 \
    --weights fill_ratio=4.0,surface_ratio=2.0,interior_ratio=1.5,bbox_fill_ratio=1.0,height_envelope_void_ratio=0.75,component_count=0.4,largest_component_ratio=2.0 \
    --constraint fill_ratio=0.028:0.033 \
    --constraint surface_ratio=0.86:0.89 \
    --constraint bbox_fill_ratio=0.225:0.25 \
    --constraint height_envelope_void_ratio=0.49:0.54 \
    --constraint component_count=4:14 \
    --constraint largest_component_ratio=0.986:0.996 \
    --sample-penalty-constraint fill_ratio=0.018:0.048 \
    --sample-penalty-constraint surface_ratio=0.80:0.97 \
    --sample-penalty-constraint interior_ratio=0.03:0.25 \
    --sample-penalty-constraint bbox_fill_ratio=0.14:0.38 \
    --sample-penalty-constraint height_envelope_void_ratio=0.35:0.75 \
    --sample-penalty-constraint component_count=2:20 \
    --sample-penalty-constraint largest_component_ratio=0.88:0.9995 \
    --sample-penalty-weight "$penalty_weight" \
    --primary-score-ceiling "$ceiling" \
    --output-dir "$out" \
    --variant "policy_v5_2_5_nohard_qrerank_scoreceil_${name}" \
    --top-k 8 --random-starts 10 --max-passes 80 \
    --preview-count 32 --panel 190 --thumb-width 300 --max-points 80000 \
    --seed "$seed"
  echo "[$(date -Is)] done $name"
}

run_selector tight00255_w005_s8291 0.00255 0.005 8291
run_selector tight00255_w01_s8293 0.00255 0.01 8293
run_selector tight00265_w01_s8295 0.00265 0.01 8295
run_selector base0028_w002_s8297 0.0028 0.002 8297
run_selector base0028_w01_s8299 0.0028 0.01 8299

"$PY" - "$OUT_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for path in sorted(root.glob("*/summary_all.json")):
    data = json.loads(path.read_text())
    if data:
        row = dict(data[0])
        row["run"] = path.parent.name
        rows.append(row)

by_score = sorted(rows, key=lambda row: (float(row.get("score", 1e9)), float(row.get("sample_penalty", 1e9))))
by_penalty_under_baseline = sorted(
    [row for row in rows if float(row.get("score", 1e9)) <= 0.002529],
    key=lambda row: (float(row.get("sample_penalty", 1e9)), float(row.get("score", 1e9))),
)
(root / "summary_all_runs.json").write_text(json.dumps(by_score, indent=2, sort_keys=True) + "\n")
(root / "summary_under_baseline_by_penalty.json").write_text(json.dumps(by_penalty_under_baseline, indent=2, sort_keys=True) + "\n")
print(json.dumps({"by_score": by_score, "under_baseline_by_penalty": by_penalty_under_baseline}, sort_keys=True))
PY

echo "[$(date -Is)] seed sweep done"
