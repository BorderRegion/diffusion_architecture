#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/ubuntu/mc_build_data
REPO=/home/ubuntu/litai
OUT="$ROOT/v100/factorized_occupancy32_f8_to_f4_v1"
LOG_DIR="$ROOT/sync_logs"
mkdir -p "$OUT" "$LOG_DIR"

cd "$REPO"

python3 -m py_compile mc_preprocess/train_factorized_occupancy.py

python3 -m mc_preprocess.train_factorized_occupancy \
  "$ROOT/factorized/patch32_aug_whole_hq_v1_occmat512" \
  --output-dir "$OUT" \
  --input-factor 8 \
  --target-factor 4 \
  --steps 5000 \
  --batch-size 32 \
  --workers 4 \
  --cache-shards 4 \
  --base-channels 48 \
  --blocks-per-scale 2 \
  --lr 2e-4 \
  --weight-decay 1e-4 \
  --pos-weight 4.0 \
  --dice-weight 1.0 \
  --grad-clip 1.0 \
  --amp \
  --log-every 50 \
  --val-every 250 \
  --val-batches 8 \
  --save-every 1000 \
  2>&1 | tee "$LOG_DIR/factorized_occupancy32_f8_to_f4_v1.log"
