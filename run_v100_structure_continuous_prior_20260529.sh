#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/root/litai}"
PY="${PY:-/root/miniconda3/bin/python}"
ROOT="${ROOT:-/root/autodl-tmp/mc_build_data/v100}"
DATA="${DATA:-$ROOT/patch64_hq_nowarn_aug10k_v1_occmat512}"
BASE_PRIOR="${BASE_PRIOR:-$ROOT/patch64_hq_nowarn_f2_layout_edge_bitcount_maskgit_prior_oracle_v1/checkpoint_best_nll.pt}"
REF_F1="${REF_F1:-$ROOT/factorized64_hq_nowarn_cellpattern_f2_to_f1_v1/checkpoint_best_iou.pt}"

OUT="${OUT:-$ROOT/patch64_hq_nowarn_f2_layout_edgebit_structure_continuous_mlp_prior_v1}"
SAMPLE_ROOT="${SAMPLE_ROOT:-$ROOT/structure_continuous_mlp_prior_samples_20260529}"

cd "$REPO"
mkdir -p "$OUT" "$SAMPLE_ROOT"

PYTHONPATH="$REPO" "$PY" -m py_compile \
  mc_preprocess/train_factorized_layout_masked_token_prior.py \
  mc_preprocess/sample_factorized_layout_masked_token_pipeline.py

train_prior() {
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.train_factorized_layout_masked_token_prior "$DATA" \
    --output-dir "$OUT" \
    --factor 2 \
    --token-block 2 \
    --condition-mode structure_continuous \
    --layout-mode edge_bitcount \
    --steps "${STEPS:-1200}" \
    --batch-size "${BATCH_SIZE:-8}" \
    --workers "${WORKERS:-8}" \
    --cache-shards "${CACHE_SHARDS:-8}" \
    --d-model 256 \
    --layers 6 \
    --heads 8 \
    --dropout 0.10 \
    --ff-mult 4 \
    --mask-min-ratio 0.10 \
    --mask-max-ratio 1.0 \
    --val-mask-ratio 1.0 \
    --full-mask-prob 0.25 \
    --nonzero-mask-multiplier 4.0 \
    --nonzero-loss-weight 16.0 \
    --bitcount-loss-weight 0.35 \
    --bitcount-nonzero-loss-weight 2.0 \
    --condition-dropout 0.15 \
    --continuous-condition-hidden "${CONTINUOUS_CONDITION_HIDDEN:-256}" \
    --continuous-condition-layers "${CONTINUOUS_CONDITION_LAYERS:-2}" \
    --continuous-condition-proj-dropout "${CONTINUOUS_CONDITION_PROJ_DROPOUT:-0.05}" \
    --lr 8e-5 \
    --weight-decay 0.01 \
    --grad-clip 1.0 \
    --amp \
    --seed "${SEED:-8077}" \
    --log-every 25 \
    --val-every 200 \
    --val-batches 12 \
    --save-every 600 \
    --resume "$BASE_PRIOR" \
    --resume-compatible-model-only
}

sample_target() {
  local name="$1"
  local fill_bucket="$2"
  local fill_ratio="$3"
  local component_count="$4"
  local largest_ratio="$5"
  local bbox_fill="$6"
  local hvoid="$7"
  local surface="$8"
  local interior="$9"
  local seed="${10}"
  local out="$SAMPLE_ROOT/$name"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.sample_factorized_layout_masked_token_pipeline "$DATA" \
    --output-dir "$out" \
    --layout-masked-token-prior-checkpoint "$OUT/checkpoint_best_nll.pt" \
    --refiner-f1 "$REF_F1" \
    --count "${COUNT:-16}" \
    --candidate-count "${CANDIDATE_COUNT:-96}" \
    --sample-batch-size "${SAMPLE_BATCH_SIZE:-2}" \
    --fill-bucket "$fill_bucket" \
    --crop-kind whole_padded \
    --footprint-bucket medium \
    --height-bucket tall \
    --continuous-fill-ratio "$fill_ratio" \
    --continuous-component-count "$component_count" \
    --continuous-largest-component-ratio "$largest_ratio" \
    --continuous-bbox-fill-ratio "$bbox_fill" \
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
    --quality-target fill_ratio="$fill_ratio" \
    --quality-target surface_ratio="$surface" \
    --quality-target interior_ratio="$interior" \
    --quality-target bbox_fill_ratio="$bbox_fill" \
    --quality-target height_envelope_void_ratio="$hvoid" \
    --quality-target component_count="$component_count" \
    --quality-target largest_component_ratio="$largest_ratio" \
    --quality-weights "fill_ratio=4.0,surface_ratio=2.0,interior_ratio=1.5,bbox_fill_ratio=1.0,height_envelope_void_ratio=0.75,component_count=0.4,largest_component_ratio=2.0" \
    --quality-constraint fill_ratio=0.010:0.120 \
    --quality-constraint surface_ratio=0.65:0.98 \
    --quality-constraint interior_ratio=0.02:0.35 \
    --quality-constraint bbox_fill_ratio=0.12:0.45 \
    --quality-constraint height_envelope_void_ratio=0.25:0.80 \
    --quality-constraint component_count=1:24 \
    --quality-constraint largest_component_ratio=0.85:0.9999 \
    --quality-constraint-weight 25 \
    --seed "$seed" \
    --panel 190 \
    --thumb-width 300 \
    --max-points 80000
}

if [ "${SKIP_TRAIN:-0}" != "1" ]; then
  train_prior
fi

if [ "${SKIP_SAMPLE:-0}" != "1" ]; then
  sample_target "2_5pct_target" 2_5pct 0.0303 8.48 0.98943 0.23669 0.51765 0.87583 0.12417 9011
  sample_target "5_10pct_target" 5_10pct 0.0639 4.68 0.9934 0.2939 0.4577 0.7600 0.2400 9012
fi
