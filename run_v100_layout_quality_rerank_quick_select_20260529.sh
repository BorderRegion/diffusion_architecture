#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/root/litai}"
PY="${PY:-/root/miniconda3/bin/python}"
ROOT="${ROOT:-/root/autodl-tmp/mc_build_data/v100}"
OUTROOT="${OUTROOT:-$ROOT/generated_policy_applied_2_5_v5_tool_nohard_quality_rerank_quick_v1}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"

mkdir -p "$OUTROOT" "$LOG_DIR"
cd "$REPO"

COMMON_TARGETS=(
  --target fill_ratio=0.0303
  --target surface_ratio=0.87583
  --target interior_ratio=0.12417
  --target bbox_fill_ratio=0.23669
  --target height_envelope_void_ratio=0.51765
  --target component_count=8.48
  --target largest_component_ratio=0.98943
)
COMMON_CONSTRAINTS=(
  --constraint fill_ratio=0.028:0.033
  --constraint surface_ratio=0.86:0.89
  --constraint bbox_fill_ratio=0.225:0.25
  --constraint height_envelope_void_ratio=0.49:0.54
  --constraint component_count=4:14
  --constraint largest_component_ratio=0.986:0.996
)
COMMON_SAMPLE_PENALTY=(
  --sample-penalty-constraint fill_ratio=0.018:0.048
  --sample-penalty-constraint surface_ratio=0.80:0.97
  --sample-penalty-constraint interior_ratio=0.03:0.25
  --sample-penalty-constraint bbox_fill_ratio=0.14:0.38
  --sample-penalty-constraint height_envelope_void_ratio=0.35:0.75
  --sample-penalty-constraint component_count=2:20
  --sample-penalty-constraint largest_component_ratio=0.88:0.9995
  --sample-penalty-weight 0.0005
)
COMMON_WEIGHTS="fill_ratio=4.0,surface_ratio=2.0,interior_ratio=1.5,bbox_fill_ratio=1.0,height_envelope_void_ratio=0.75,component_count=0.4,largest_component_ratio=2.0"

run_case() {
  local tag="$1"
  local q32="$2"
  local q34="$3"
  local nohard="$4"
  local out="$OUTROOT/$tag"
  echo "[$(date -Is)] quick select $tag q32=$q32 q34=$q34 nohard=$nohard"

  local candidates=(
    --candidate "old_sparse_surface_lowthr/denoise_t0p2=$ROOT/generated_denoise_sparse25_surface_best_lowthr_eval_2_5_bitcount_data_v1/denoise_t0p2"
    --candidate "edge_bitcount_seed6922/denoise_t0p26=$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6922_eval_v1/denoise_t0p26"
    --candidate "edge_bitcount_seed6923/denoise_t0p32=$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6923_eval_v1/denoise_t0p32"
    --candidate "edgebit_prior_nohard_pool/pool_denoise_t0p34=$ROOT/generated_sparse_surface_2_5_edgebit_prior_fresh_nohard_sweep_merged_v1/pool_denoise_t0p34"
    --candidate "low_largest_joint/softgate_f0p5_t0p6=$ROOT/generated_joint_refiner_eval_2_5_bitcount_data_v1/softgate_f0p5_t0p6"
  )
  local required="old_sparse_surface_lowthr,edge_bitcount_seed6922,edge_bitcount_seed6923,edgebit_prior_nohard_pool,low_largest_joint"
  local combo=5
  local ranges=(
    --count-range old_sparse_surface_lowthr=4:4
    --count-range edge_bitcount_seed6922=18:18
    --count-range edge_bitcount_seed6923=8:8
    --count-range edgebit_prior_nohard_pool="${nohard}:${nohard}"
    --count-range low_largest_joint=10:10
  )
  if [ "$q32" -gt 0 ]; then
    candidates+=(--candidate "edgebit_qrerank32/pool_denoise_t0p32=$ROOT/generated_sparse_surface_2_5_edgebit_quality_rerank_merged_v1/pool_denoise_t0p32")
    required="$required,edgebit_qrerank32"
    combo=$((combo + 1))
    ranges+=(--count-range edgebit_qrerank32="${q32}:${q32}")
  fi
  if [ "$q34" -gt 0 ]; then
    candidates+=(--candidate "edgebit_qrerank34/pool_denoise_t0p34=$ROOT/generated_sparse_surface_2_5_edgebit_quality_rerank_merged_v1/pool_denoise_t0p34")
    required="$required,edgebit_qrerank34"
    combo=$((combo + 1))
    ranges+=(--count-range edgebit_qrerank34="${q34}:${q34}")
  fi

  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.select_decode_samples \
    "${candidates[@]}" \
    --required-groups "$required" --combo-size "$combo" --total-count 64 \
    "${ranges[@]}" \
    "${COMMON_TARGETS[@]}" --weights "$COMMON_WEIGHTS" "${COMMON_CONSTRAINTS[@]}" \
    "${COMMON_SAMPLE_PENALTY[@]}" \
    --output-dir "$out" --variant "$tag" \
    --top-k 4 --random-starts 4 --max-passes 32 \
    --preview-count 16 --panel 190 --thumb-width 300 --max-points 80000 \
    --seed 8171
}

run_case q32_4 4 0 20
run_case q32_8 8 0 16
run_case q34_4 0 4 20
run_case q34_8 0 8 16
run_case q32_4_q34_4 4 4 16

"$PY" - <<'PY'
import json
from pathlib import Path

root = Path("/root/autodl-tmp/mc_build_data/v100/generated_policy_applied_2_5_v5_tool_nohard_quality_rerank_quick_v1")
rows = []
for path in sorted(root.glob("*/summary_all.json")):
    rows.extend(json.loads(path.read_text(encoding="utf-8")))
print(json.dumps(rows, ensure_ascii=False, indent=2, sort_keys=True))
PY

echo "[$(date -Is)] done quick qrerank selectors"
