#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/root/litai}"
PY="${PY:-/root/miniconda3/bin/python}"
ROOT="${ROOT:-/root/autodl-tmp/mc_build_data/v100}"
DATA="${DATA:-$ROOT/patch64_hq_nowarn_aug10k_v1_occmat512}"
REF_DIR="${REF_DIR:-$ROOT/factorized64_hq_nowarn_cellpattern_f2_to_f1_v1}"
REF="${REF:-$REF_DIR/checkpoint_best_iou.pt}"
OUT="${OUT:-$ROOT/patch64_hq_nowarn_f2_maskgit_prior_cropfix_cfg_v1}"
SAMPLE_ROOT="${SAMPLE_ROOT:-$ROOT/patch64_hq_nowarn_f2_maskgit_samples_cropfix_cfg_v1}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"

mkdir -p "$REF_DIR" "$OUT" "$SAMPLE_ROOT" "$LOG_DIR" "$DATA/reports"
cd "$REPO"

echo "[$(date -Is)] start V100 cropfix CFG route"
nvidia-smi || true

for path in "$DATA/reports/summary.json" "$DATA/patch_manifest.jsonl" "$DATA/shard_manifest.jsonl"; do
  if [ ! -e "$path" ]; then
    echo "missing required data path: $path" >&2
    exit 2
  fi
done

PYTHONPATH="$REPO" "$PY" -m py_compile \
  mc_preprocess/train_factorized_token_transformer_prior.py \
  mc_preprocess/train_factorized_masked_token_prior.py \
  mc_preprocess/sample_factorized_masked_token_pipeline.py \
  mc_preprocess/summarize_factorized_token_conditions.py \
  mc_preprocess/train_factorized_cell_refiner.py \
  mc_preprocess/validate_factorized_patches.py

PYTHONPATH="$REPO" "$PY" -m mc_preprocess.validate_factorized_patches "$DATA" --workers 4 \
  2>&1 | tee "$LOG_DIR/validate_patch64_hq_nowarn_aug10k_v1_occmat512.log"

PYTHONPATH="$REPO" "$PY" -m mc_preprocess.summarize_factorized_token_conditions "$DATA" \
  --split train --factor 2 --token-block 2 --top 16 --estimate-limit-per-condition 96 \
  --output-json "$DATA/reports/token_condition_summary_f2_train_v100.json" \
  2>&1 | tee "$LOG_DIR/token_condition_summary_f2_train_v100.log"

if [ ! -e "$REF" ]; then
  echo "[$(date -Is)] training f2->f1 cell-pattern refiner: $REF_DIR"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.train_factorized_cell_refiner "$DATA" \
    --output-dir "$REF_DIR" --input-factor 2 --target-factor 1 \
    --steps 2200 --batch-size 8 --workers 4 --cache-shards 8 \
    --base-channels 96 --blocks 6 \
    --lr 2e-4 --weight-decay 1e-4 --pos-weight 2.0 --dice-weight 0.5 --inactive-weight 0.25 \
    --dice-restrict-to-budget --val-restrict-to-budget --val-thresholds 0.35,0.4,0.45,0.5,0.55 \
    --amp --log-every 50 --val-every 200 --val-batches 12 --save-every 600 --seed 5701 \
    2>&1 | tee "$LOG_DIR/factorized64_hq_nowarn_cellpattern_f2_to_f1_v1.log"
else
  echo "[$(date -Is)] using existing refiner: $REF"
fi

PYTHONPATH="$REPO" "$PY" -m mc_preprocess.train_factorized_masked_token_prior "$DATA" \
  --output-dir "$OUT" --factor 2 --token-block 2 --condition-mode structure \
  --steps 1800 --batch-size 6 --workers 4 --cache-shards 8 \
  --d-model 256 --layers 6 --heads 8 --dropout 0.1 --ff-mult 4 \
  --mask-min-ratio 0.1 --mask-max-ratio 1.0 --full-mask-prob 0.35 \
  --nonzero-mask-multiplier 3.0 --val-mask-ratio 1.0 --nonzero-loss-weight 16.0 \
  --condition-dropout 0.15 \
  --lr 2e-4 --amp --log-every 50 --val-every 200 --val-batches 12 \
  --save-every 600 --seed 5801 \
  2>&1 | tee "$LOG_DIR/patch64_hq_nowarn_f2_maskgit_prior_cropfix_cfg_v1.log"

PRIOR="$OUT/checkpoint_best_nll.pt"
if [ ! -e "$PRIOR" ]; then
  PRIOR="$OUT/checkpoint_last.pt"
fi

sample_condition() {
  local fill="$1"
  local footprint="$2"
  local height="$3"
  local filter="$4"
  local guidance="$5"
  local suffix="$fill-${footprint}-${height}-${filter}-cfg${guidance}"
  local sample_out="$SAMPLE_ROOT/$suffix"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.sample_factorized_masked_token_pipeline "$DATA" \
    --output-dir "$sample_out" --masked-token-prior-checkpoint "$PRIOR" --refiner-f1 "$REF" \
    --count 8 --sample-batch-size 2 --sample-steps 24 --temperature 0.9 --top-k 80 --top-p 0.95 \
    --keep-schedule cosine --fill-bucket "$fill" --crop-kind whole_padded \
    --footprint-bucket "$footprint" --height-bucket "$height" --target-token-nonzero-from-data \
    --guidance-scale "$guidance" \
    --coarse-component-filter "$filter" --coarse-min-largest-ratio 0.45 \
    --threshold-f1 0.5 --decode-mode-f1 threshold --restrict-to-budget \
    --seed 5802 --panel 190 --thumb-width 300 --max-points 80000 \
    2>&1 | tee "$LOG_DIR/sample_${suffix}.log"
}

sample_condition 2_5pct medium tall none 1.0
sample_condition 2_5pct medium tall none 1.4
sample_condition 2_5pct medium tall largest-if-fragmented 1.4
sample_condition 5_10pct medium tall none 1.0
sample_condition 5_10pct medium tall none 1.4
sample_condition 5_10pct medium tall largest-if-fragmented 1.4

ROOT="$SAMPLE_ROOT" PYTHONPATH="$REPO" "$PY" - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["ROOT"])
rows = []
for path in sorted(root.glob("*/summary.json")):
    data = json.loads(path.read_text(encoding="utf-8"))
    rows.append({
        "name": path.parent.name,
        "avg_fill_ratio": data.get("avg_fill_ratio"),
        "avg_largest_component_ratio": data.get("avg_largest_component_ratio"),
        "target_token_nonzero_ratio": data.get("sampling", {}).get("target_token_nonzero_ratio"),
        "target_samples": data.get("sampling", {}).get("target_token_nonzero_ratio_samples"),
        "guidance_scale": data.get("sampling", {}).get("guidance_scale"),
    })
print(json.dumps(rows, ensure_ascii=False, indent=2, sort_keys=True))
PY

echo "[$(date -Is)] done V100 cropfix CFG route"
