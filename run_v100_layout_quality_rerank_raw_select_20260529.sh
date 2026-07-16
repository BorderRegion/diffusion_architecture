#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/root/litai}"
PY="${PY:-/root/miniconda3/bin/python}"
ROOT="${ROOT:-/root/autodl-tmp/mc_build_data/v100}"
SAMPLE_ROOT="${SAMPLE_ROOT:-$ROOT/patch64_hq_nowarn_f2_layout_edgebit_quality_rerank_samples_v1}"
MERGE_ROOT="${MERGE_ROOT:-$ROOT/generated_sparse_surface_2_5_edgebit_quality_rerank_raw_merged_v1}"
SELECT_ROOT="${SELECT_ROOT:-$ROOT/generated_policy_applied_2_5_v5_tool_nohard_quality_rerank_raw_quick_v1}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"
SEEDS="${SEEDS:-8121 8131 8141 8151}"
COUNT="${COUNT:-32}"
CANDIDATE_COUNT="${CANDIDATE_COUNT:-128}"

mkdir -p "$MERGE_ROOT" "$SELECT_ROOT" "$LOG_DIR"
cd "$REPO"

echo "[$(date -Is)] start raw qrerank merge and selectors"
PYTHONPATH="$REPO" "$PY" -m py_compile mc_preprocess/mix_generated_samples.py mc_preprocess/select_decode_samples.py

inputs=()
for seed in $SEEDS; do
  dir="$SAMPLE_ROOT/2_5pct-medium-tall-layout-edgebit-qrerank-temp075-cfg1.0-seed${seed}-count${COUNT}-cand${CANDIDATE_COUNT}"
  path="$dir/samples.npz"
  if [ ! -f "$path" ]; then
    echo "missing raw qrerank samples: $path" >&2
    exit 2
  fi
  inputs+=(--input "raw_seed${seed}=$path")
done

PYTHONPATH="$REPO" "$PY" -m mc_preprocess.mix_generated_samples "${inputs[@]}" \
  --output-dir "$MERGE_ROOT" \
  --variant pool_raw_qrerank \
  --preview-count 16 --panel 190 --thumb-width 300 --max-points 80000 \
  --seed 8181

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
  local raw_count="$2"
  local nohard="$3"
  local out="$SELECT_ROOT/$tag"
  echo "[$(date -Is)] raw select $tag raw=$raw_count nohard=$nohard"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.select_decode_samples \
    --candidate "old_sparse_surface_lowthr/denoise_t0p2=$ROOT/generated_denoise_sparse25_surface_best_lowthr_eval_2_5_bitcount_data_v1/denoise_t0p2" \
    --candidate "edge_bitcount_seed6922/denoise_t0p26=$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6922_eval_v1/denoise_t0p26" \
    --candidate "edge_bitcount_seed6923/denoise_t0p32=$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6923_eval_v1/denoise_t0p32" \
    --candidate "edgebit_prior_nohard_pool/pool_denoise_t0p34=$ROOT/generated_sparse_surface_2_5_edgebit_prior_fresh_nohard_sweep_merged_v1/pool_denoise_t0p34" \
    --candidate "edgebit_qrerank_raw/pool_raw_qrerank=$MERGE_ROOT/pool_raw_qrerank" \
    --candidate "low_largest_joint/softgate_f0p5_t0p6=$ROOT/generated_joint_refiner_eval_2_5_bitcount_data_v1/softgate_f0p5_t0p6" \
    --required-groups old_sparse_surface_lowthr,edge_bitcount_seed6922,edge_bitcount_seed6923,edgebit_prior_nohard_pool,edgebit_qrerank_raw,low_largest_joint \
    --combo-size 6 --total-count 64 \
    --count-range old_sparse_surface_lowthr=4:4 \
    --count-range edge_bitcount_seed6922=18:18 \
    --count-range edge_bitcount_seed6923=8:8 \
    --count-range edgebit_prior_nohard_pool="${nohard}:${nohard}" \
    --count-range edgebit_qrerank_raw="${raw_count}:${raw_count}" \
    --count-range low_largest_joint=10:10 \
    "${COMMON_TARGETS[@]}" --weights "$COMMON_WEIGHTS" "${COMMON_CONSTRAINTS[@]}" \
    "${COMMON_SAMPLE_PENALTY[@]}" \
    --output-dir "$out" --variant "$tag" \
    --top-k 4 --random-starts 8 --max-passes 48 \
    --preview-count 16 --panel 190 --thumb-width 300 --max-points 80000 \
    --seed 8182
}

run_case raw_4 4 20
run_case raw_8 8 16
run_case raw_12 12 12
run_case raw_16 16 8

"$PY" - <<'PY'
import json
from pathlib import Path

root = Path("/root/autodl-tmp/mc_build_data/v100/generated_policy_applied_2_5_v5_tool_nohard_quality_rerank_raw_quick_v1")
rows = []
for path in sorted(root.glob("*/summary_all.json")):
    rows.extend(json.loads(path.read_text(encoding="utf-8")))
print(json.dumps(rows, ensure_ascii=False, indent=2, sort_keys=True))
PY

echo "[$(date -Is)] done raw qrerank selectors"
