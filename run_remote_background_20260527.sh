#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/ubuntu/mc_build_data
REPO=/home/ubuntu/litai
RUN_ID=background_20260527_factorized_candidates
LOG_DIR="$ROOT/sync_logs"
mkdir -p "$LOG_DIR"

cd "$REPO"

{
  echo "[$(date -Is)] start $RUN_ID"
  python3 -m py_compile \
    mc_preprocess/smoke_factorized_training.py \
    mc_preprocess/import_schematic_files.py \
    mc_preprocess/schematic.py

  if python3 -c 'import torch' >/dev/null 2>&1; then
    python3 -m mc_preprocess.smoke_factorized_training \
      "$ROOT/factorized/patch32_aug_whole_hq_v1_occmat512" \
      --split train \
      --steps 8 \
      --batch-size 4 \
      --workers 2 \
      --cache-shards 2 \
      --limit 128 \
      --downsample-factor 8 \
      --output "$ROOT/factorized/patch32_aug_whole_hq_v1_occmat512/reports/smoke_factorized_training_f8.json"
  else
    echo "torch not available in python3; running factorized validation instead of training smoke"
    python3 -m mc_preprocess.validate_factorized_patches \
      "$ROOT/factorized/patch32_aug_whole_hq_v1_occmat512" \
      --workers 8
  fi

  CANDIDATE_INPUT="$ROOT/external/candidate_downloads_20260527/unpacked"
  CANDIDATE_PRE="$ROOT/preprocessed/candidate_downloads_20260527_litematic_v1"
  if [ -d "$CANDIDATE_INPUT" ]; then
    python3 -m mc_preprocess.import_schematic_files \
      --input-dir "$CANDIDATE_INPUT" \
      --output-dir "$CANDIDATE_PRE" \
      --source-name candidate_downloads_20260527 \
      --max-volume 25000000 \
      --progress-every 25

    python3 -m mc_preprocess.audit_building_sources \
      --dataset-dir "$CANDIDATE_PRE" \
      --output-dir "$ROOT/audits/candidate_downloads_20260527_litematic_v1_p32" \
      --patch-size 32 \
      --workers 16 \
      --progress-every 50

    python3 -m mc_preprocess.audit_building_sources \
      --dataset-dir "$CANDIDATE_PRE" \
      --output-dir "$ROOT/audits/candidate_downloads_20260527_litematic_v1_p64" \
      --patch-size 64 \
      --workers 16 \
      --progress-every 50
  else
    echo "candidate input not found: $CANDIDATE_INPUT"
  fi

  echo "[$(date -Is)] done $RUN_ID"
} >"$LOG_DIR/${RUN_ID}.log" 2>&1
