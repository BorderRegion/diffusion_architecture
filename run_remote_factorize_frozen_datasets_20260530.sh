#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/ubuntu/mc_build_data}"
REPO="${REPO:-/home/ubuntu/litai}"
PY="${PY:-python3}"
WORKERS="${WORKERS:-10}"
VOCAB_SIZE="${VOCAB_SIZE:-512}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"

mkdir -p "$ROOT/factorized" "$LOG_DIR"
cd "$REPO"

echo "[$(date -Is)] compile factorization tools"
PYTHONPATH="$REPO" "$PY" -m py_compile \
  mc_preprocess/build_vocab.py \
  mc_preprocess/export_factorized_patches.py \
  mc_preprocess/validate_factorized_patches.py

factorize_one() {
  local name="$1"
  local export_dir="$2"
  local out_dir="$3"
  local include_labels="${4:-}"

  echo "[$(date -Is)] factorize $name"
  if [ ! -f "$export_dir/patch_manifest.jsonl" ]; then
    echo "missing patch manifest: $export_dir/patch_manifest.jsonl" >&2
    return 2
  fi

  if [ ! -f "$export_dir/train_vocab/block_id_to_vocab_${VOCAB_SIZE}.npy" ]; then
    echo "[$(date -Is)] build vocab for $name"
    PYTHONPATH="$REPO" "$PY" -m mc_preprocess.build_vocab "$export_dir" \
      --max-vocab "$VOCAB_SIZE" \
      --workers "$WORKERS" \
      2>&1 | tee "$LOG_DIR/${name}_build_vocab.log"
  else
    echo "[$(date -Is)] reuse vocab for $name"
  fi

  if [ ! -f "$out_dir/reports/summary.json" ]; then
    echo "[$(date -Is)] export factorized shards for $name"
    args=(
      "$export_dir"
      --output-dir "$out_dir"
      --material-vocab-size "$VOCAB_SIZE"
      --downsample-factors 2,4,8
      --workers "$WORKERS"
    )
    if [ -n "$include_labels" ]; then
      args+=(--include-labels "$include_labels")
    fi
    PYTHONPATH="$REPO" "$PY" -m mc_preprocess.export_factorized_patches "${args[@]}" \
      2>&1 | tee "$LOG_DIR/${name}_export_factorized.log"
  else
    echo "[$(date -Is)] reuse factorized summary for $name"
  fi

  echo "[$(date -Is)] validate factorized $name"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.validate_factorized_patches "$out_dir" \
    --workers "$WORKERS" \
    2>&1 | tee "$LOG_DIR/${name}_validate_factorized.log"
}

factorize_one \
  native_shift_aug30k_geomfilter_f2f4f8 \
  "$ROOT/exports/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_20260530_v1" \
  "$ROOT/factorized/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_f2f4f8_20260530_occmat512" \
  "building"

factorize_one \
  cityjson_19_batch_geomfilter_f2f4f8 \
  "$ROOT/exports/patch64_3dbag_cityjson_19_batch_merged_20260530_geomfilter_v1" \
  "$ROOT/factorized/patch64_3dbag_cityjson_19_batch_geomfilter_f2f4f8_20260530_occmat512" \
  "building,cityjson_voxelized,occupancy_only"

factorize_one \
  cityjson_structure_aug40k_f2f4f8 \
  "$ROOT/exports/patch64_3dbag_cityjson_four_batch_structure_aug40k_20260530_v1" \
  "$ROOT/factorized/patch64_3dbag_cityjson_four_batch_structure_aug40k_f2f4f8_20260530_occmat512" \
  "building,structure_augmented,synthetic_geometry,occupancy_only"

echo "[$(date -Is)] done"
df -h /
