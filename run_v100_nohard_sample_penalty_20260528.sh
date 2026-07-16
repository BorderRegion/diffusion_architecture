#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/root/litai}"
PY="${PY:-/root/miniconda3/bin/python}"
ROOT="${ROOT:-/root/autodl-tmp/mc_build_data/v100}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"

mkdir -p "$LOG_DIR"
cd "$REPO"

echo "[$(date -Is)] start no-hard 64 soft sample-penalty sweep"

PYTHONPATH="$REPO" "$PY" -m py_compile mc_preprocess/select_decode_samples.py

run_weight() {
  local tag="$1"
  local weight="$2"
  local out="$ROOT/generated_policy_applied_2_5_v5_tool_nohard_pool64_sample_penalty_${tag}_v1"
  mkdir -p "$out"
  echo "[$(date -Is)] run sample penalty $tag weight=$weight"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.select_decode_samples \
    --candidate old_sparse_surface_lowthr/denoise_t0p2="$ROOT/generated_denoise_sparse25_surface_best_lowthr_eval_2_5_bitcount_data_v1/denoise_t0p2" \
    --candidate edge_bitcount_seed6922/denoise_t0p26="$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6922_eval_v1/denoise_t0p26" \
    --candidate edge_bitcount_seed6923/denoise_t0p32="$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6923_eval_v1/denoise_t0p32" \
    --candidate edgebit_prior_nohard_pool/pool_denoise_t0p34="$ROOT/generated_sparse_surface_2_5_edgebit_prior_fresh_nohard_sweep_merged_v1/pool_denoise_t0p34" \
    --candidate low_largest_joint/softgate_f0p5_t0p6="$ROOT/generated_joint_refiner_eval_2_5_bitcount_data_v1/softgate_f0p5_t0p6" \
    --required-groups old_sparse_surface_lowthr,edge_bitcount_seed6922,edge_bitcount_seed6923,edgebit_prior_nohard_pool,low_largest_joint \
    --combo-size 5 --total-count 64 \
    --count-range old_sparse_surface_lowthr=4:4 \
    --count-range edge_bitcount_seed6922=18:18 \
    --count-range edge_bitcount_seed6923=8:8 \
    --count-range edgebit_prior_nohard_pool=24:24 \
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
    --sample-penalty-weight "$weight" \
    --output-dir "$out" \
    --variant "policy_v5_2_5_nohard_pool64_sample_penalty_${tag}_v1" \
    --top-k 16 --random-starts 24 --max-passes 96 \
    --preview-count 32 --panel 190 --thumb-width 300 --max-points 80000 \
    --seed 7941
}

run_weight w0002 0.0002 2>&1 | tee "$LOG_DIR/nohard_sample_penalty_w0002.log"
run_weight w0005 0.0005 2>&1 | tee "$LOG_DIR/nohard_sample_penalty_w0005.log"

"$PY" - <<'PY'
import json
from pathlib import Path

root = Path("/root/autodl-tmp/mc_build_data/v100")
for name in [
    "generated_policy_applied_2_5_v5_tool_nohard_pool64_fixed_v1",
    "generated_policy_applied_2_5_v5_tool_nohard_pool64_sample_penalty_w0002_v1",
    "generated_policy_applied_2_5_v5_tool_nohard_pool64_sample_penalty_w0005_v1",
]:
    p = root / name / "summary_all.json"
    print(f"--- {name}")
    if p.exists():
        print(json.dumps(json.loads(p.read_text(encoding="utf-8")), ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print("missing")
PY

echo "[$(date -Is)] done no-hard 64 soft sample-penalty sweep"
