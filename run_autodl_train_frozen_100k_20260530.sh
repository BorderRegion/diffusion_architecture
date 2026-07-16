#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/root/litai}"
PY="${PY:-/root/miniconda3/bin/python}"
ROOT="${ROOT:-/root/autodl-tmp/mc_build_data/v100}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"

CITY_DATA="${CITY_DATA:-$ROOT/patch64_3dbag_cityjson_19_batch_geomfilter_f2f4f8_20260530_occmat512}"
NATIVE_DATA="${NATIVE_DATA:-$ROOT/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_f2f4f8_20260530_occmat512}"
AUG_DATA="${AUG_DATA:-$ROOT/patch64_3dbag_cityjson_four_batch_structure_aug40k_f2f4f8_20260530_occmat512}"

BASE_PRIOR="${BASE_PRIOR:-$ROOT/patch64_hq_nowarn_f2_layout_edgebit_structure_continuous_prior_v1/checkpoint_best_nll.pt}"
BASE_CELL="${BASE_CELL:-$ROOT/factorized64_hq_nowarn_cellpattern_f2_to_f1_v1/checkpoint_best_iou.pt}"

CITY_PRIOR_OUT="${CITY_PRIOR_OUT:-$ROOT/frozen100k_cityjson_f2_layout_edgebit_structure_continuous_prior_v1}"
NATIVE_PRIOR_OUT="${NATIVE_PRIOR_OUT:-$ROOT/frozen100k_native30k_f2_layout_edgebit_structure_continuous_prior_ft_v1}"
NATIVE_CELL_OUT="${NATIVE_CELL_OUT:-$ROOT/frozen100k_native30k_cellpattern_f2_to_f1_ft_v1}"
NATIVE_MATERIAL_OUT="${NATIVE_MATERIAL_OUT:-$ROOT/frozen100k_native30k_material_refinerocc_v1}"

mkdir -p "$LOG_DIR"
cd "$REPO"

echo "[$(date -Is)] train frozen 100k route"
nvidia-smi || true

for path in "$CITY_DATA/patch_manifest.jsonl" "$NATIVE_DATA/patch_manifest.jsonl" "$BASE_PRIOR" "$BASE_CELL"; do
  if [ ! -e "$path" ]; then
    echo "missing required path: $path" >&2
    exit 2
  fi
done

PYTHONPATH="$REPO" "$PY" -m py_compile \
  mc_preprocess/train_factorized_layout_masked_token_prior.py \
  mc_preprocess/train_factorized_cell_refiner.py \
  mc_preprocess/train_factorized_material.py

run_city_prior() {
  if [ -f "$CITY_PRIOR_OUT/checkpoint_last.pt" ]; then
    echo "[$(date -Is)] reuse city prior checkpoint_last"
    return 0
  fi
  echo "[$(date -Is)] train CityJSON structure prior"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.train_factorized_layout_masked_token_prior "$CITY_DATA" \
    --output-dir "$CITY_PRIOR_OUT" \
    --factor 2 \
    --token-block 2 \
    --condition-mode structure_continuous \
    --layout-mode edge_bitcount \
    --steps "${CITY_PRIOR_STEPS:-2400}" \
    --batch-size "${CITY_PRIOR_BATCH:-8}" \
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
    --continuous-condition-hidden 256 \
    --continuous-condition-layers 1 \
    --lr "${CITY_PRIOR_LR:-8e-5}" \
    --weight-decay 0.01 \
    --grad-clip 1.0 \
    --amp \
    --seed 20260530 \
    --log-every 25 \
    --val-every 300 \
    --val-batches 12 \
    --save-every 1200 \
    --resume "$BASE_PRIOR" \
    --resume-compatible-model-only \
    2>&1 | tee "$LOG_DIR/frozen100k_city_prior.log"
}

run_native_prior() {
  if [ -f "$NATIVE_PRIOR_OUT/checkpoint_last.pt" ]; then
    echo "[$(date -Is)] reuse native prior checkpoint_last"
    return 0
  fi
  local resume="$CITY_PRIOR_OUT/checkpoint_best_nll.pt"
  if [ ! -f "$resume" ]; then
    resume="$CITY_PRIOR_OUT/checkpoint_last.pt"
  fi
  if [ ! -f "$resume" ]; then
    echo "missing CityJSON prior checkpoint for native fine-tune" >&2
    return 3
  fi
  echo "[$(date -Is)] fine-tune native structure prior from $resume"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.train_factorized_layout_masked_token_prior "$NATIVE_DATA" \
    --output-dir "$NATIVE_PRIOR_OUT" \
    --factor 2 \
    --token-block 2 \
    --condition-mode structure_continuous \
    --layout-mode edge_bitcount \
    --steps "${NATIVE_PRIOR_STEPS:-1400}" \
    --batch-size "${NATIVE_PRIOR_BATCH:-8}" \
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
    --continuous-condition-hidden 256 \
    --continuous-condition-layers 1 \
    --lr "${NATIVE_PRIOR_LR:-5e-5}" \
    --weight-decay 0.01 \
    --grad-clip 1.0 \
    --amp \
    --seed 20260531 \
    --log-every 25 \
    --val-every 200 \
    --val-batches 8 \
    --save-every 700 \
    --resume "$resume" \
    --resume-compatible-model-only \
    2>&1 | tee "$LOG_DIR/frozen100k_native_prior_ft.log"
}

run_native_cell() {
  if [ -f "$NATIVE_CELL_OUT/checkpoint_last.pt" ]; then
    echo "[$(date -Is)] reuse native cell refiner checkpoint_last"
    return 0
  fi
  echo "[$(date -Is)] fine-tune native f2-to-f1 cell refiner"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.train_factorized_cell_refiner "$NATIVE_DATA" \
    --output-dir "$NATIVE_CELL_OUT" \
    --input-factor 2 \
    --target-factor 1 \
    --steps "${NATIVE_CELL_STEPS:-1800}" \
    --batch-size "${NATIVE_CELL_BATCH:-6}" \
    --workers "${WORKERS:-8}" \
    --cache-shards "${CACHE_SHARDS:-8}" \
    --base-channels 96 \
    --blocks 6 \
    --pos-weight 2.0 \
    --dice-weight 0.5 \
    --inactive-weight 0.25 \
    --dice-restrict-to-budget \
    --lr "${NATIVE_CELL_LR:-8e-5}" \
    --weight-decay 1e-4 \
    --grad-clip 1.0 \
    --amp \
    --seed 20260532 \
    --log-every 25 \
    --val-every 200 \
    --val-batches 8 \
    --val-thresholds 0.45,0.50,0.55 \
    --val-restrict-to-budget \
    --save-every 900 \
    --resume "$BASE_CELL" \
    --resume-model-only \
    2>&1 | tee "$LOG_DIR/frozen100k_native_cell_ft.log"
}

run_native_material() {
  if [ -f "$NATIVE_MATERIAL_OUT/checkpoint_last.pt" ]; then
    echo "[$(date -Is)] reuse native material checkpoint_last"
    return 0
  fi
  local occ_ref="$NATIVE_CELL_OUT/checkpoint_best_iou.pt"
  if [ ! -f "$occ_ref" ]; then
    occ_ref="$NATIVE_CELL_OUT/checkpoint_last.pt"
  fi
  if [ ! -f "$occ_ref" ]; then
    echo "missing native occupancy refiner for material training" >&2
    return 4
  fi
  echo "[$(date -Is)] train native material model from occupancy refiner $occ_ref"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.train_factorized_material "$NATIVE_DATA" \
    --output-dir "$NATIVE_MATERIAL_OUT" \
    --steps "${NATIVE_MATERIAL_STEPS:-1800}" \
    --batch-size "${NATIVE_MATERIAL_BATCH:-2}" \
    --workers "${WORKERS:-8}" \
    --cache-shards "${CACHE_SHARDS:-8}" \
    --base-channels 32 \
    --blocks 1 \
    --input-factor 2 \
    --surface-channel \
    --occupancy-source refiner \
    --occupancy-refiner "$occ_ref" \
    --occupancy-threshold 0.5 \
    --restrict-to-budget \
    --supervise-intersection-only \
    --lr "${NATIVE_MATERIAL_LR:-1e-4}" \
    --weight-decay 1e-4 \
    --label-smoothing 0.02 \
    --grad-clip 1.0 \
    --amp \
    --seed 20260533 \
    --log-every 25 \
    --val-every 200 \
    --val-batches 8 \
    --save-every 900 \
    2>&1 | tee "$LOG_DIR/frozen100k_native_material.log"
}

run_city_prior
run_native_prior
run_native_cell
run_native_material

echo "[$(date -Is)] done frozen 100k route"
nvidia-smi || true
