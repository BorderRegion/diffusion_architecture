#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/root/litai}"
PY="${PY:-/root/miniconda3/bin/python}"
ROOT="${ROOT:-/root/autodl-tmp/mc_build_data/v100}"

DATA="${DATA:-$ROOT/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_f2f4f8_20260530_occmat512}"
PRIOR="${PRIOR:-$ROOT/frozen100k_native30k_f2_layout_edgebit_structure_continuous_prior_ft_v1/checkpoint_best_nll.pt}"
REF_F1="${REF_F1:-$ROOT/frozen100k_native30k_cellpattern_f2_to_f1_ft_v1/checkpoint_best_iou.pt}"
MAT="${MAT:-$ROOT/frozen100k_native30k_material_refinerocc_v1/checkpoint_best_accuracy.pt}"

GEN_ROOT="${GEN_ROOT:-$ROOT/generated_frozen100k_material_candidate_pools_20260530}"
MERGE_ROOT="${MERGE_ROOT:-$ROOT/generated_frozen100k_material_merged_pools_20260530}"
SEL_ROOT="${SEL_ROOT:-$ROOT/generated_frozen100k_material_selected_20260530}"

SELECTED_COUNT="${SELECTED_COUNT:-16}"
CANDIDATE_COUNT="${CANDIDATE_COUNT:-96}"
SAMPLE_BATCH_SIZE="${SAMPLE_BATCH_SIZE:-2}"
MATERIAL_BATCH_SIZE="${MATERIAL_BATCH_SIZE:-1}"
CANDIDATE_PREVIEW_COUNT="${CANDIDATE_PREVIEW_COUNT:-8}"
MERGE_PREVIEW_COUNT="${MERGE_PREVIEW_COUNT:-8}"
QUALITY_WEIGHTS="${QUALITY_WEIGHTS:-fill_ratio=4.0,surface_ratio=2.0,interior_ratio=1.5,bbox_fill_ratio=1.0,height_envelope_void_ratio=1.0,component_count=0.5,largest_component_ratio=2.5}"
POST_KEEP_COMPONENTS="${POST_KEEP_COMPONENTS:-1}"
POST_MIN_COMPONENT_VOXELS="${POST_MIN_COMPONENT_VOXELS:-64}"
POST_MIN_COMPONENT_RATIO="${POST_MIN_COMPONENT_RATIO:-0}"
POST_FILL_VOIDS="${POST_FILL_VOIDS:-32}"
POST_CLOSE_ITERS="${POST_CLOSE_ITERS:-0}"

cd "$REPO"
mkdir -p "$GEN_ROOT" "$MERGE_ROOT" "$SEL_ROOT"

PYTHONPATH="$REPO" "$PY" -m py_compile \
  mc_preprocess/structure_metrics.py \
  mc_preprocess/sample_factorized_pipeline.py \
  mc_preprocess/sample_factorized_layout_masked_token_pipeline.py \
  mc_preprocess/mix_generated_samples.py \
  mc_preprocess/select_decode_samples.py

for path in "$DATA/patch_manifest.jsonl" "$PRIOR" "$REF_F1" "$MAT" "$DATA/material_vocab_512.json"; do
  if [ ! -e "$path" ]; then
    echo "missing required path: $path" >&2
    exit 2
  fi
done

run_pool() {
  local name="$1" mode="$2" fill_bucket="$3" fill="$4" comps="$5" largest="$6" bbox="$7" hvoid="$8" surface="$9" interior="${10}" seed="${11}"
  local out="$GEN_ROOT/$name"
  if [ -f "$out/candidates/summary.json" ]; then
    echo "[$(date -Is)] reuse pool $out"
    return 0
  fi
  local rank_args=()
  if [ "$mode" = "ranked" ]; then
    rank_args=(--layout-template-rank-by-target --layout-template-ranked-pool "${RANKED_POOL:-512}")
  fi
  echo "[$(date -Is)] generate material pool $name mode=$mode seed=$seed candidates=$CANDIDATE_COUNT"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.sample_factorized_layout_masked_token_pipeline "$DATA" \
    --output-dir "$out" \
    --layout-masked-token-prior-checkpoint "$PRIOR" \
    --refiner-f1 "$REF_F1" \
    --material-checkpoint "$MAT" \
    --material-batch-size "$MATERIAL_BATCH_SIZE" \
    --count "$SELECTED_COUNT" \
    --candidate-count "$CANDIDATE_COUNT" \
    --sample-batch-size "$SAMPLE_BATCH_SIZE" \
    --save-candidates \
    --candidate-preview-count "$CANDIDATE_PREVIEW_COUNT" \
    --fill-bucket "$fill_bucket" \
    --crop-kind whole_padded \
    --footprint-bucket medium \
    --height-bucket tall \
    --continuous-fill-ratio "$fill" \
    --continuous-component-count "$comps" \
    --continuous-largest-component-ratio "$largest" \
    --continuous-bbox-fill-ratio "$bbox" \
    --continuous-hvoid-ratio "$hvoid" \
    --continuous-surface-ratio "$surface" \
    --continuous-interior-ratio "$interior" \
    --temperature "${TEMPERATURE:-0.75}" \
    --top-k "${TOP_K:-40}" \
    --top-p "${TOP_P:-0.9}" \
    --sample-steps "${SAMPLE_STEPS:-40}" \
    --keep-schedule cosine \
    --guidance-scale "${GUIDANCE_SCALE:-1.15}" \
    --enforce-layout-envelope \
    --coarse-component-filter largest-if-fragmented \
    --coarse-min-largest-ratio 0.999 \
    --threshold-f1 0.5 \
    --decode-mode-f1 threshold \
    --restrict-to-budget \
    --layout-template-split train \
    --target-token-bitcount-from-template \
    "${rank_args[@]}" \
    --quality-target fill_ratio="$fill" \
    --quality-target surface_ratio="$surface" \
    --quality-target interior_ratio="$interior" \
    --quality-target bbox_fill_ratio="$bbox" \
    --quality-target height_envelope_void_ratio="$hvoid" \
    --quality-target component_count="$comps" \
    --quality-target largest_component_ratio="$largest" \
    --quality-weights "$QUALITY_WEIGHTS" \
    --quality-constraint fill_ratio=0.010:0.120 \
    --quality-constraint surface_ratio=0.65:0.98 \
    --quality-constraint interior_ratio=0.02:0.35 \
    --quality-constraint bbox_fill_ratio=0.12:0.45 \
    --quality-constraint height_envelope_void_ratio=0.25:0.80 \
    --quality-constraint component_count=1:24 \
    --quality-constraint largest_component_ratio=0.85:0.9999 \
    --quality-constraint-weight 25 \
    --post-keep-components "$POST_KEEP_COMPONENTS" \
    --post-min-component-voxels "$POST_MIN_COMPONENT_VOXELS" \
    --post-min-component-ratio "$POST_MIN_COMPONENT_RATIO" \
    --post-fill-voids "$POST_FILL_VOIDS" \
    --post-close-iters "$POST_CLOSE_ITERS" \
    --seed "$seed" \
    --panel 190 \
    --thumb-width 300 \
    --max-points 80000
}

mix_pool() {
  local out="$1" variant="$2" first="$3" second="$4" seed="$5"
  if [ -f "$out/$variant/summary.json" ]; then
    echo "[$(date -Is)] reuse merged pool $out/$variant"
    return 0
  fi
  echo "[$(date -Is)] merge material pool $out/$variant"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.mix_generated_samples \
    --input s1="$first/samples.npz" \
    --input s2="$second/samples.npz" \
    --output-dir "$out" \
    --variant "$variant" \
    --factorized-dir "$DATA" \
    --post-keep-components "$POST_KEEP_COMPONENTS" \
    --post-min-component-voxels "$POST_MIN_COMPONENT_VOXELS" \
    --post-min-component-ratio "$POST_MIN_COMPONENT_RATIO" \
    --post-fill-voids "$POST_FILL_VOIDS" \
    --post-close-iters "$POST_CLOSE_ITERS" \
    --preview-count "$MERGE_PREVIEW_COUNT" \
    --panel 190 \
    --thumb-width 300 \
    --max-points 80000 \
    --seed "$seed"
}

select_two() {
  local name="$1" fill="$2" comps="$3" largest="$4" bbox="$5" hvoid="$6" surface="$7" interior="$8"
  local random_all="$9" ranked_all="${10}" seed="${11}"
  local out="$SEL_ROOT/$name"
  if [ -f "$out/selected/summary.json" ]; then
    echo "[$(date -Is)] reuse material selection $out"
    return 0
  fi
  echo "[$(date -Is)] select material mixed pool $name"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.select_decode_samples \
    --candidate random="$random_all" \
    --candidate ranked="$ranked_all" \
    --combo-size 2 \
    --total-count "$SELECTED_COUNT" \
    --count-range random=0:"$SELECTED_COUNT" \
    --count-range ranked=0:"$SELECTED_COUNT" \
    --target fill_ratio="$fill" \
    --target surface_ratio="$surface" \
    --target interior_ratio="$interior" \
    --target bbox_fill_ratio="$bbox" \
    --target height_envelope_void_ratio="$hvoid" \
    --target component_count="$comps" \
    --target largest_component_ratio="$largest" \
    --weights "$QUALITY_WEIGHTS" \
    --constraint fill_ratio=0.010:0.120 \
    --constraint surface_ratio=0.65:0.98 \
    --constraint interior_ratio=0.02:0.35 \
    --constraint bbox_fill_ratio=0.12:0.45 \
    --constraint height_envelope_void_ratio=0.25:0.80 \
    --constraint component_count=1:24 \
    --constraint largest_component_ratio=0.85:0.9999 \
    --sample-constraint fill_ratio=0.010:0.120 \
    --sample-constraint surface_ratio=0.65:0.98 \
    --sample-constraint interior_ratio=0.02:0.35 \
    --sample-constraint bbox_fill_ratio=0.12:0.45 \
    --sample-constraint height_envelope_void_ratio=0.25:0.80 \
    --sample-constraint component_count=1:24 \
    --sample-constraint largest_component_ratio=0.85:0.9999 \
    --output-dir "$out" \
    --variant selected \
    --factorized-dir "$DATA" \
    --post-keep-components "$POST_KEEP_COMPONENTS" \
    --post-min-component-voxels "$POST_MIN_COMPONENT_VOXELS" \
    --post-min-component-ratio "$POST_MIN_COMPONENT_RATIO" \
    --post-fill-voids "$POST_FILL_VOIDS" \
    --post-close-iters "$POST_CLOSE_ITERS" \
    --top-k 16 \
    --random-starts "${RANDOM_STARTS:-64}" \
    --max-passes "${MAX_PASSES:-192}" \
    --preview-count "$SELECTED_COUNT" \
    --panel 190 \
    --thumb-width 300 \
    --max-points 80000 \
    --seed "$seed"
}

run_pool 2_5_random_s1 random 2_5pct 0.0303 8.48 0.98943 0.23669 0.51765 0.87583 0.12417 "${SEED_2_5_RANDOM_S1:-9511}"
run_pool 2_5_ranked_s1 ranked 2_5pct 0.0303 8.48 0.98943 0.23669 0.51765 0.87583 0.12417 "${SEED_2_5_RANKED_S1:-9512}"
run_pool 2_5_random_s2 random 2_5pct 0.0303 8.48 0.98943 0.23669 0.51765 0.87583 0.12417 "${SEED_2_5_RANDOM_S2:-9611}"
run_pool 2_5_ranked_s2 ranked 2_5pct 0.0303 8.48 0.98943 0.23669 0.51765 0.87583 0.12417 "${SEED_2_5_RANKED_S2:-9612}"

run_pool 5_10_random_s1 random 5_10pct 0.0639 4.68 0.9934 0.2939 0.4577 0.7600 0.2400 "${SEED_5_10_RANDOM_S1:-9521}"
run_pool 5_10_ranked_s1 ranked 5_10pct 0.0639 4.68 0.9934 0.2939 0.4577 0.7600 0.2400 "${SEED_5_10_RANKED_S1:-9522}"
run_pool 5_10_random_s2 random 5_10pct 0.0639 4.68 0.9934 0.2939 0.4577 0.7600 0.2400 "${SEED_5_10_RANDOM_S2:-9621}"
run_pool 5_10_ranked_s2 ranked 5_10pct 0.0639 4.68 0.9934 0.2939 0.4577 0.7600 0.2400 "${SEED_5_10_RANKED_S2:-9622}"

mix_pool "$MERGE_ROOT/2_5_random_all" candidates "$GEN_ROOT/2_5_random_s1/candidates" "$GEN_ROOT/2_5_random_s2/candidates" "${SEED_2_5_MERGE_RANDOM:-9811}"
mix_pool "$MERGE_ROOT/2_5_ranked_all" candidates "$GEN_ROOT/2_5_ranked_s1/candidates" "$GEN_ROOT/2_5_ranked_s2/candidates" "${SEED_2_5_MERGE_RANKED:-9812}"
mix_pool "$MERGE_ROOT/5_10_random_all" candidates "$GEN_ROOT/5_10_random_s1/candidates" "$GEN_ROOT/5_10_random_s2/candidates" "${SEED_5_10_MERGE_RANDOM:-9821}"
mix_pool "$MERGE_ROOT/5_10_ranked_all" candidates "$GEN_ROOT/5_10_ranked_s1/candidates" "$GEN_ROOT/5_10_ranked_s2/candidates" "${SEED_5_10_MERGE_RANKED:-9822}"

select_two 2_5_multiseed_material 0.0303 8.48 0.98943 0.23669 0.51765 0.87583 0.12417 \
  "$MERGE_ROOT/2_5_random_all/candidates" "$MERGE_ROOT/2_5_ranked_all/candidates" "${SEED_2_5_SELECT:-9711}"
select_two 5_10_multiseed_material 0.0639 4.68 0.9934 0.2939 0.4577 0.7600 0.2400 \
  "$MERGE_ROOT/5_10_random_all/candidates" "$MERGE_ROOT/5_10_ranked_all/candidates" "${SEED_5_10_SELECT:-9712}"

echo "[$(date -Is)] done frozen100k material sampling"
