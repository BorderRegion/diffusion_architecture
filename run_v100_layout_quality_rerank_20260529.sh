#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/root/litai}"
PY="${PY:-/root/miniconda3/bin/python}"
ROOT="${ROOT:-/root/autodl-tmp/mc_build_data/v100}"
DATA="${DATA:-$ROOT/patch64_hq_nowarn_aug10k_v1_occmat512}"
PRIOR="${PRIOR:-$ROOT/patch64_hq_nowarn_f2_layout_edge_bitcount_maskgit_prior_oracle_v1/checkpoint_best_nll.pt}"
REF_F1="${REF_F1:-$ROOT/factorized64_hq_nowarn_cellpattern_f2_to_f1_v1/checkpoint_best_iou.pt}"
JOINT_REF="${JOINT_REF:-$ROOT/factorized64_hq_nowarn_joint_cellpattern_f2_to_f1_v1/checkpoint_best_softgate_iou.pt}"
DENOISE_REF="${DENOISE_REF:-$ROOT/factorized64_hq_nowarn_denoise_transformer_f2_to_f1_sparse25_surface_v1/checkpoint_best_iou.pt}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"

SAMPLE_ROOT="${SAMPLE_ROOT:-$ROOT/patch64_hq_nowarn_f2_layout_edgebit_quality_rerank_samples_v1}"
EVAL_ROOT="${EVAL_ROOT:-$ROOT/generated_sparse_surface_2_5_edgebit_quality_rerank_eval_v1}"
MERGE_ROOT="${MERGE_ROOT:-$ROOT/generated_sparse_surface_2_5_edgebit_quality_rerank_merged_v1}"
SELECT_ROOT="${SELECT_ROOT:-$ROOT/generated_policy_applied_2_5_v5_tool_nohard_quality_rerank_pool64_v1}"

SEEDS="${SEEDS:-8121 8131 8141 8151}"
COUNT="${COUNT:-32}"
CANDIDATE_COUNT="${CANDIDATE_COUNT:-128}"
THRESHOLDS="${THRESHOLDS:-0.26,0.28,0.3,0.32,0.34,0.36,0.38}"

mkdir -p "$SAMPLE_ROOT" "$EVAL_ROOT" "$MERGE_ROOT" "$SELECT_ROOT" "$LOG_DIR"
cd "$REPO"

echo "[$(date -Is)] start layout edgebit quality-rerank route"
nvidia-smi || true

for path in "$DATA/patch_manifest.jsonl" "$DATA/shard_manifest.jsonl" "$PRIOR" "$REF_F1" "$JOINT_REF" "$DENOISE_REF"; do
  if [ ! -e "$path" ]; then
    echo "missing required path: $path" >&2
    exit 2
  fi
done

PYTHONPATH="$REPO" "$PY" -m py_compile \
  mc_preprocess/sample_factorized_layout_masked_token_pipeline.py \
  mc_preprocess/evaluate_generated_denoise_refiner.py \
  mc_preprocess/mix_generated_samples.py \
  mc_preprocess/select_decode_samples.py

QUALITY_TARGETS=(
  --quality-target fill_ratio=0.0303
  --quality-target surface_ratio=0.87583
  --quality-target interior_ratio=0.12417
  --quality-target bbox_fill_ratio=0.23669
  --quality-target height_envelope_void_ratio=0.51765
  --quality-target component_count=8.48
  --quality-target largest_component_ratio=0.98943
)
QUALITY_CONSTRAINTS=(
  --quality-constraint fill_ratio=0.018:0.048
  --quality-constraint surface_ratio=0.80:0.97
  --quality-constraint interior_ratio=0.03:0.25
  --quality-constraint bbox_fill_ratio=0.14:0.38
  --quality-constraint height_envelope_void_ratio=0.35:0.75
  --quality-constraint component_count=2:20
  --quality-constraint largest_component_ratio=0.88:0.9995
)
QUALITY_WEIGHTS="fill_ratio=4.0,surface_ratio=2.0,interior_ratio=1.5,bbox_fill_ratio=1.0,height_envelope_void_ratio=0.75,component_count=0.4,largest_component_ratio=2.0"

sample_seed() {
  local seed="$1"
  local out="$SAMPLE_ROOT/2_5pct-medium-tall-layout-edgebit-qrerank-temp075-cfg1.0-seed${seed}-count${COUNT}-cand${CANDIDATE_COUNT}"
  if [ -f "$out/samples.npz" ]; then
    echo "[$(date -Is)] reuse sampled seed $seed: $out"
    return 0
  fi
  echo "[$(date -Is)] sample qrerank seed $seed count=$COUNT candidates=$CANDIDATE_COUNT"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.sample_factorized_layout_masked_token_pipeline "$DATA" \
    --output-dir "$out" \
    --layout-masked-token-prior-checkpoint "$PRIOR" \
    --refiner-f1 "$REF_F1" \
    --count "$COUNT" --candidate-count "$CANDIDATE_COUNT" --sample-batch-size 2 \
    --fill-bucket 2_5pct --crop-kind whole_padded --footprint-bucket medium --height-bucket tall \
    --temperature 0.75 --top-k 40 --top-p 0.9 --sample-steps 40 --keep-schedule cosine \
    --guidance-scale 1.0 --enforce-layout-envelope \
    --coarse-component-filter largest-if-fragmented --coarse-min-largest-ratio 0.999 \
    --threshold-f1 0.5 --decode-mode-f1 threshold --restrict-to-budget \
    --layout-template-split train --target-token-bitcount-from-template \
    "${QUALITY_TARGETS[@]}" \
    --quality-weights "$QUALITY_WEIGHTS" \
    "${QUALITY_CONSTRAINTS[@]}" \
    --quality-constraint-weight 25 \
    --seed "$seed" --panel 190 --thumb-width 300 --max-points 80000
}

decode_seed() {
  local seed="$1"
  local sample_dir="$SAMPLE_ROOT/2_5pct-medium-tall-layout-edgebit-qrerank-temp075-cfg1.0-seed${seed}-count${COUNT}-cand${CANDIDATE_COUNT}"
  local out="$EVAL_ROOT/seed${seed}"
  if [ -f "$out/summary_all.json" ]; then
    echo "[$(date -Is)] reuse decoded seed $seed: $out"
    return 0
  fi
  echo "[$(date -Is)] decode qrerank seed $seed"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.evaluate_generated_denoise_refiner "$sample_dir/samples.npz" \
    --output-dir "$out" \
    --joint-refiner "$JOINT_REF" \
    --denoise-refiner "$DENOISE_REF" \
    --input-factor 2 --patch-size 64 \
    --thresholds "$THRESHOLDS" \
    --sample-batch-size 4 --preview-count 16 \
    --panel 190 --thumb-width 300 --max-points 80000 \
    --seed "$((seed + 1000))"
}

for seed in $SEEDS; do
  sample_seed "$seed" 2>&1 | tee "$LOG_DIR/layout_qrerank_sample_seed${seed}.log"
  decode_seed "$seed" 2>&1 | tee "$LOG_DIR/layout_qrerank_decode_seed${seed}.log"
done

merge_threshold() {
  local variant="$1"
  local args=()
  for seed in $SEEDS; do
    local path="$EVAL_ROOT/seed${seed}/$variant/samples.npz"
    if [ -f "$path" ]; then
      args+=(--input "qrerank_seed${seed}=$path")
    fi
  done
  if [ "${#args[@]}" -eq 0 ]; then
    echo "no inputs found for $variant" >&2
    exit 3
  fi
  echo "[$(date -Is)] merge $variant qrerank pool from ${#args[@]} seeds"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.mix_generated_samples "${args[@]}" \
    --output-dir "$MERGE_ROOT" \
    --variant "pool_${variant}" \
    --preview-count 16 --panel 190 --thumb-width 300 --max-points 80000 \
    --seed 8161
}

for variant in denoise_t0p28 denoise_t0p3 denoise_t0p32 denoise_t0p34 denoise_t0p36; do
  merge_threshold "$variant" 2>&1 | tee "$LOG_DIR/layout_qrerank_merge_${variant}.log"
done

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
COMMON_WEIGHTS="fill_ratio=4.0,surface_ratio=2.0,interior_ratio=1.5,bbox_fill_ratio=1.0,height_envelope_void_ratio=0.75,component_count=0.4,largest_component_ratio=2.0"

echo "[$(date -Is)] select qrerank pool competition"
PYTHONPATH="$REPO" "$PY" -m mc_preprocess.select_decode_samples \
  --candidate old_sparse_surface_lowthr/denoise_t0p2="$ROOT/generated_denoise_sparse25_surface_best_lowthr_eval_2_5_bitcount_data_v1/denoise_t0p2" \
  --candidate edge_bitcount_seed6922/denoise_t0p26="$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6922_eval_v1/denoise_t0p26" \
  --candidate edge_bitcount_seed6923/denoise_t0p32="$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6923_eval_v1/denoise_t0p32" \
  --candidate edgebit_prior_nohard_pool/pool_denoise_t0p34="$ROOT/generated_sparse_surface_2_5_edgebit_prior_fresh_nohard_sweep_merged_v1/pool_denoise_t0p34" \
  --candidate edgebit_qrerank32/pool_denoise_t0p32="$MERGE_ROOT/pool_denoise_t0p32" \
  --candidate edgebit_qrerank34/pool_denoise_t0p34="$MERGE_ROOT/pool_denoise_t0p34" \
  --candidate low_largest_joint/softgate_f0p5_t0p6="$ROOT/generated_joint_refiner_eval_2_5_bitcount_data_v1/softgate_f0p5_t0p6" \
  --required-groups old_sparse_surface_lowthr,edge_bitcount_seed6922,edge_bitcount_seed6923,edgebit_prior_nohard_pool,edgebit_qrerank32,edgebit_qrerank34,low_largest_joint \
  --combo-size 7 --total-count 64 \
  --count-range old_sparse_surface_lowthr=4:4 \
  --count-range edge_bitcount_seed6922=18:18 \
  --count-range edge_bitcount_seed6923=8:8 \
  --count-range edgebit_prior_nohard_pool=10:24 \
  --count-range edgebit_qrerank32=0:12 \
  --count-range edgebit_qrerank34=0:12 \
  --count-range low_largest_joint=10:10 \
  "${COMMON_TARGETS[@]}" --weights "$COMMON_WEIGHTS" "${COMMON_CONSTRAINTS[@]}" \
  --sample-penalty-constraint fill_ratio=0.018:0.048 \
  --sample-penalty-constraint surface_ratio=0.80:0.97 \
  --sample-penalty-constraint interior_ratio=0.03:0.25 \
  --sample-penalty-constraint bbox_fill_ratio=0.14:0.38 \
  --sample-penalty-constraint height_envelope_void_ratio=0.35:0.75 \
  --sample-penalty-constraint component_count=2:20 \
  --sample-penalty-constraint largest_component_ratio=0.88:0.9995 \
  --sample-penalty-weight 0.0005 \
  --output-dir "$SELECT_ROOT" \
  --variant policy_v5_2_5_nohard_qrerank_pool64_v1 \
  --top-k 16 --random-starts 24 --max-passes 96 \
  --preview-count 32 --panel 190 --thumb-width 300 --max-points 80000 \
  --seed 8162 2>&1 | tee "$LOG_DIR/layout_qrerank_select_pool64.log"

"$PY" - <<'PY'
import json
from pathlib import Path

root = Path("/root/autodl-tmp/mc_build_data/v100")
for name in [
    "generated_policy_applied_2_5_v5_tool_nohard_pool64_fixed_v1",
    "generated_policy_applied_2_5_v5_tool_nohard_pool64_sample_penalty_w0005_v1",
    "generated_policy_applied_2_5_v5_tool_nohard_quality_rerank_pool64_v1",
]:
    p = root / name / "summary_all.json"
    print(f"--- {name}")
    if p.exists():
        print(json.dumps(json.loads(p.read_text(encoding="utf-8")), ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print("missing")
PY

echo "[$(date -Is)] done layout edgebit quality-rerank route"
