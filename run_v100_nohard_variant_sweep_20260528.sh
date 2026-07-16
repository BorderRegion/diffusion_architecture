#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/root/litai}"
PY="${PY:-/root/miniconda3/bin/python}"
ROOT="${ROOT:-/root/autodl-tmp/mc_build_data/v100}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"
OUT="${OUT:-$ROOT/generated_policy_applied_2_5_v5_tool_nohard_pool64_variant_sweep_v1}"

mkdir -p "$LOG_DIR" "$OUT"
cd "$REPO"

echo "[$(date -Is)] start no-hard 64 variant sweep"

PYTHONPATH="$REPO" "$PY" -m py_compile mc_preprocess/select_decode_samples.py

PYTHONPATH="$REPO" "$PY" -m mc_preprocess.select_decode_samples \
  --candidate old_sparse_surface_lowthr/denoise_t0p18="$ROOT/generated_denoise_sparse25_surface_best_lowthr_eval_2_5_bitcount_data_v1/denoise_t0p18" \
  --candidate old_sparse_surface_lowthr/denoise_t0p2="$ROOT/generated_denoise_sparse25_surface_best_lowthr_eval_2_5_bitcount_data_v1/denoise_t0p2" \
  --candidate old_sparse_surface_lowthr/denoise_t0p22="$ROOT/generated_denoise_sparse25_surface_best_lowthr_eval_2_5_bitcount_data_v1/denoise_t0p22" \
  --candidate old_sparse_surface_lowthr/denoise_t0p24="$ROOT/generated_denoise_sparse25_surface_best_lowthr_eval_2_5_bitcount_data_v1/denoise_t0p24" \
  --candidate edge_bitcount_seed6922/denoise_t0p26="$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6922_eval_v1/denoise_t0p26" \
  --candidate edge_bitcount_seed6922/denoise_t0p28="$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6922_eval_v1/denoise_t0p28" \
  --candidate edge_bitcount_seed6922/denoise_t0p3="$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6922_eval_v1/denoise_t0p3" \
  --candidate edge_bitcount_seed6922/denoise_t0p32="$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6922_eval_v1/denoise_t0p32" \
  --candidate edge_bitcount_seed6923/denoise_t0p32="$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6923_eval_v1/denoise_t0p32" \
  --candidate edge_bitcount_seed6923/denoise_t0p34="$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6923_eval_v1/denoise_t0p34" \
  --candidate edgebit_prior_nohard_pool/pool_denoise_t0p32="$ROOT/generated_sparse_surface_2_5_edgebit_prior_fresh_nohard_sweep_merged_v1/pool_denoise_t0p32" \
  --candidate edgebit_prior_nohard_pool/pool_denoise_t0p34="$ROOT/generated_sparse_surface_2_5_edgebit_prior_fresh_nohard_sweep_merged_v1/pool_denoise_t0p34" \
  --candidate low_largest_joint/softgate_f0p4_t0p5="$ROOT/generated_joint_refiner_eval_2_5_bitcount_data_v1/softgate_f0p4_t0p5" \
  --candidate low_largest_joint/softgate_f0p4_t0p55="$ROOT/generated_joint_refiner_eval_2_5_bitcount_data_v1/softgate_f0p4_t0p55" \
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
  --output-dir "$OUT" \
  --variant policy_v5_2_5_nohard_pool64_variant_sweep_v1 \
  --top-k 20 --random-starts 2 --max-passes 32 \
  --preview-count 16 --panel 190 --thumb-width 300 --max-points 80000 \
  --seed 7921 2>&1 | tee "$LOG_DIR/nohard_variant_sweep64.log"

echo "[$(date -Is)] done no-hard 64 variant sweep"
