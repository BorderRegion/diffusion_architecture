#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/root/litai}"
PY="${PY:-/root/miniconda3/bin/python}"
ROOT="${ROOT:-/root/autodl-tmp/mc_build_data/v100}"
DATA="${DATA:-$ROOT/patch64_hq_nowarn_aug10k_v1_occmat512}"
JOINT_REF="${JOINT_REF:-$ROOT/factorized64_hq_nowarn_joint_cellpattern_f2_to_f1_v1/checkpoint_best_softgate_iou.pt}"
BASE_DENOISE="${BASE_DENOISE:-$ROOT/factorized64_hq_nowarn_denoise_transformer_f2_to_f1_sparse25_surface_v1/checkpoint_best_iou.pt}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"

OUT="${OUT:-$ROOT/factorized64_hq_nowarn_denoise_transformer_noiselevel_f2_to_f1_sparse25_surface_v1}"
SMOKE_OUT="${SMOKE_OUT:-$ROOT/factorized64_hq_nowarn_denoise_transformer_noiselevel_smoke_v1}"
EVAL_ROOT="${EVAL_ROOT:-$ROOT/generated_sparse_surface_2_5_edgebit_prior_fresh_nohard_noiselevel_eval_v1}"
MERGE_ROOT="${MERGE_ROOT:-$ROOT/generated_sparse_surface_2_5_edgebit_prior_fresh_nohard_noiselevel_merged_v1}"
SELECT_FIXED_ROOT="${SELECT_FIXED_ROOT:-$ROOT/generated_policy_applied_2_5_v5_tool_nohard_noiselevel_pool64_fixed_v1}"
SELECT_PENALTY_ROOT="${SELECT_PENALTY_ROOT:-$ROOT/generated_policy_applied_2_5_v5_tool_nohard_noiselevel_pool64_sample_penalty_w0005_v1}"

TRAIN_STEPS="${TRAIN_STEPS:-2400}"
SEEDS="${SEEDS:-6952 6962 6972 6982 6992}"
NOISE_LEVELS="${NOISE_LEVELS:-0,0.02,0.04,0.06,0.08}"
THRESHOLDS="${THRESHOLDS:-0.20,0.24,0.28,0.30,0.32,0.34,0.36,0.38}"
TOP_VARIANTS="${TOP_VARIANTS:-3}"

mkdir -p "$LOG_DIR" "$OUT" "$SMOKE_OUT" "$EVAL_ROOT" "$MERGE_ROOT" "$SELECT_FIXED_ROOT" "$SELECT_PENALTY_ROOT"
cd "$REPO"

echo "[$(date -Is)] start noise-level denoise transformer experiment"
nvidia-smi || true

for path in "$DATA/patch_manifest.jsonl" "$DATA/shard_manifest.jsonl" "$JOINT_REF" "$BASE_DENOISE"; do
  if [ ! -e "$path" ]; then
    echo "missing required path: $path" >&2
    exit 2
  fi
done

PYTHONPATH="$REPO" "$PY" -m py_compile \
  mc_preprocess/train_factorized_denoise_transformer_refiner.py \
  mc_preprocess/evaluate_generated_denoise_refiner.py \
  mc_preprocess/mix_generated_samples.py \
  mc_preprocess/select_decode_samples.py

if [ ! -f "$SMOKE_OUT/checkpoint_last.pt" ]; then
  echo "[$(date -Is)] smoke train noise-level refiner"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.train_factorized_denoise_transformer_refiner "$DATA" \
    --output-dir "$SMOKE_OUT" \
    --joint-refiner "$JOINT_REF" \
    --input-factor 2 --target-factor 1 \
    --steps 20 --batch-size 4 --workers 2 --cache-shards 4 \
    --base-channels 96 --conv-blocks 2 --axial-blocks 2 --heads 4 \
    --coord-channels --noise-level-channel \
    --input-noise-std 0.02 --input-noise-std-min 0.0 --input-noise-std-max 0.08 --input-dropout-prob 0.02 \
    --lr 4e-5 --weight-decay 1e-4 \
    --pos-weight 1.2 --dice-weight 0.45 --inactive-weight 0.35 --dice-restrict-to-budget \
    --fill-loss-weight 0.8 --surface-loss-weight 0.02 --surface-ratio-loss-weight 1.0 \
    --amp --grad-clip 1.0 --seed 8801 \
    --log-every 5 --val-every 10 --val-batches 1 --val-thresholds 0.2,0.3,0.4 \
    --train-limit 64 --val-limit 16 \
    --fill-bucket 2_5pct --crop-kind whole_padded --footprint-bucket medium --height-bucket tall \
    --resume "$BASE_DENOISE" --resume-model-only --resume-allow-input-channel-growth
else
  echo "[$(date -Is)] reuse smoke checkpoint $SMOKE_OUT/checkpoint_last.pt"
fi

if [ ! -f "$OUT/checkpoint_last.pt" ]; then
  echo "[$(date -Is)] train noise-level refiner for $TRAIN_STEPS steps"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.train_factorized_denoise_transformer_refiner "$DATA" \
    --output-dir "$OUT" \
    --joint-refiner "$JOINT_REF" \
    --input-factor 2 --target-factor 1 \
    --steps "$TRAIN_STEPS" --batch-size 8 --workers 6 --cache-shards 8 \
    --base-channels 96 --conv-blocks 2 --axial-blocks 2 --heads 4 \
    --coord-channels --noise-level-channel \
    --input-noise-std 0.02 --input-noise-std-min 0.0 --input-noise-std-max 0.08 --input-dropout-prob 0.02 \
    --lr 3e-5 --weight-decay 1e-4 \
    --pos-weight 1.2 --dice-weight 0.45 --inactive-weight 0.35 --dice-restrict-to-budget \
    --fill-loss-weight 0.8 --surface-loss-weight 0.02 --surface-ratio-loss-weight 1.0 \
    --amp --grad-clip 1.0 --seed 8802 \
    --log-every 25 --val-every 200 --val-batches 8 --val-thresholds 0.18,0.2,0.24,0.28,0.32,0.36,0.4 \
    --save-every 600 \
    --fill-bucket 2_5pct --crop-kind whole_padded --footprint-bucket medium --height-bucket tall \
    --resume "$BASE_DENOISE" --resume-model-only --resume-allow-input-channel-growth
else
  echo "[$(date -Is)] reuse trained checkpoint $OUT/checkpoint_last.pt"
fi

sample_path_for_seed() {
  local seed="$1"
  if [ "$seed" = "6952" ]; then
    echo "$ROOT/patch64_hq_nowarn_f2_layout_edgebit_prior_samples_fresh_nohard_v1/2_5pct-medium-tall-layout-edgebit-prior-temp075-cfg1.0-seed6952-count32/samples.npz"
  else
    echo "$ROOT/patch64_hq_nowarn_f2_layout_edgebit_prior_samples_fresh_nohard_sweep_v1/2_5pct-medium-tall-layout-edgebit-prior-nohard-temp075-cfg1.0-seed${seed}-count32/samples.npz"
  fi
}

for seed in $SEEDS; do
  sample_npz="$(sample_path_for_seed "$seed")"
  out="$EVAL_ROOT/seed${seed}"
  if [ -f "$out/summary_all.json" ]; then
    echo "[$(date -Is)] reuse noise-level eval seed $seed"
    continue
  fi
  if [ ! -f "$sample_npz" ]; then
    echo "missing sample npz for seed $seed: $sample_npz" >&2
    exit 3
  fi
  echo "[$(date -Is)] evaluate noise-level refiner on seed $seed"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.evaluate_generated_denoise_refiner "$sample_npz" \
    --output-dir "$out" \
    --joint-refiner "$JOINT_REF" \
    --denoise-refiner "$OUT/checkpoint_best_iou.pt" \
    --input-factor 2 --patch-size 64 \
    --noise-levels "$NOISE_LEVELS" \
    --thresholds "$THRESHOLDS" \
    --sample-batch-size 4 --preview-count 4 \
    --panel 190 --thumb-width 300 --max-points 80000 \
    --seed "$((seed + 2000))"
done

echo "[$(date -Is)] score noise-level variants"
"$PY" - "$EVAL_ROOT" "$SEEDS" "$TOP_VARIANTS" <<'PY'
import json
import math
import sys
from pathlib import Path

eval_root = Path(sys.argv[1])
seeds = sys.argv[2].split()
top_n = int(sys.argv[3])
targets = {
    "fill_ratio": 0.0303,
    "surface_ratio": 0.87583,
    "interior_ratio": 0.12417,
    "bbox_fill_ratio": 0.23669,
    "height_envelope_void_ratio": 0.51765,
    "component_count": 8.48,
    "largest_component_ratio": 0.98943,
}
weights = {
    "fill_ratio": 4.0,
    "surface_ratio": 2.0,
    "interior_ratio": 1.5,
    "bbox_fill_ratio": 1.0,
    "height_envelope_void_ratio": 0.75,
    "component_count": 0.4,
    "largest_component_ratio": 2.0,
}
by_variant = {}
for seed in seeds:
    path = eval_root / f"seed{seed}" / "summary_all.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        by_variant.setdefault(str(row["variant"]), []).append(row)

scored = []
for variant, rows in sorted(by_variant.items()):
    avg = {}
    for key in targets:
        vals = [float(row[key]) for row in rows if key in row and row[key] is not None]
        if vals:
            avg[key] = sum(vals) / len(vals)
    score = 0.0
    for key, target in targets.items():
        value = avg.get(key)
        if value is None:
            score += 1e6
            continue
        score += weights[key] * (value - target) ** 2
    scored.append({"variant": variant, "score": score, "count": len(rows), **avg})
scored.sort(key=lambda row: row["score"])
(eval_root / "noiselevel_variant_scores.json").write_text(
    json.dumps(scored, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
(eval_root / "top_variants.txt").write_text(
    "\n".join(row["variant"] for row in scored[:top_n]) + "\n",
    encoding="utf-8",
)
print(json.dumps(scored[:top_n], ensure_ascii=False, indent=2, sort_keys=True))
PY

while read -r variant; do
  [ -n "$variant" ] || continue
  args=()
  for seed in $SEEDS; do
    path="$EVAL_ROOT/seed${seed}/${variant}/samples.npz"
    if [ -f "$path" ]; then
      args+=(--input "seed${seed}=$path")
    fi
  done
  if [ "${#args[@]}" -eq 0 ]; then
    echo "no inputs for variant $variant" >&2
    exit 4
  fi
  out_variant="pool_${variant}"
  if [ -f "$MERGE_ROOT/$out_variant/samples.npz" ]; then
    echo "[$(date -Is)] reuse merged $out_variant"
  else
    echo "[$(date -Is)] merge $variant into $out_variant"
    PYTHONPATH="$REPO" "$PY" -m mc_preprocess.mix_generated_samples "${args[@]}" \
      --output-dir "$MERGE_ROOT" \
      --variant "$out_variant" \
      --preview-count 16 --panel 190 --thumb-width 300 --max-points 80000 \
      --seed 8901
  fi
done < "$EVAL_ROOT/top_variants.txt"

BEST_VARIANT="$(head -n 1 "$EVAL_ROOT/top_variants.txt")"
BEST_POOL="$MERGE_ROOT/pool_${BEST_VARIANT}"
if [ ! -f "$BEST_POOL/samples.npz" ]; then
  echo "missing best merged pool: $BEST_POOL" >&2
  exit 5
fi
echo "[$(date -Is)] best noise-level pool: $BEST_POOL"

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

echo "[$(date -Is)] select fixed 64 with noise-level pool"
PYTHONPATH="$REPO" "$PY" -m mc_preprocess.select_decode_samples \
  --candidate old_sparse_surface_lowthr/denoise_t0p2="$ROOT/generated_denoise_sparse25_surface_best_lowthr_eval_2_5_bitcount_data_v1/denoise_t0p2" \
  --candidate edge_bitcount_seed6922/denoise_t0p26="$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6922_eval_v1/denoise_t0p26" \
  --candidate edge_bitcount_seed6923/denoise_t0p32="$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6923_eval_v1/denoise_t0p32" \
  --candidate edgebit_prior_noiselevel_pool/pool="$BEST_POOL" \
  --candidate low_largest_joint/softgate_f0p5_t0p6="$ROOT/generated_joint_refiner_eval_2_5_bitcount_data_v1/softgate_f0p5_t0p6" \
  --required-groups old_sparse_surface_lowthr,edge_bitcount_seed6922,edge_bitcount_seed6923,edgebit_prior_noiselevel_pool,low_largest_joint \
  --combo-size 5 --total-count 64 \
  --count-range old_sparse_surface_lowthr=4:4 \
  --count-range edge_bitcount_seed6922=18:18 \
  --count-range edge_bitcount_seed6923=8:8 \
  --count-range edgebit_prior_noiselevel_pool=24:24 \
  --count-range low_largest_joint=10:10 \
  "${COMMON_TARGETS[@]}" --weights "$COMMON_WEIGHTS" "${COMMON_CONSTRAINTS[@]}" \
  --output-dir "$SELECT_FIXED_ROOT" \
  --variant policy_v5_2_5_nohard_noiselevel_pool64_fixed_v1 \
  --top-k 16 --random-starts 24 --max-passes 96 \
  --preview-count 32 --panel 190 --thumb-width 300 --max-points 80000 \
  --seed 8902

echo "[$(date -Is)] select sample-penalty 64 with noise-level pool"
PYTHONPATH="$REPO" "$PY" -m mc_preprocess.select_decode_samples \
  --candidate old_sparse_surface_lowthr/denoise_t0p2="$ROOT/generated_denoise_sparse25_surface_best_lowthr_eval_2_5_bitcount_data_v1/denoise_t0p2" \
  --candidate edge_bitcount_seed6922/denoise_t0p26="$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6922_eval_v1/denoise_t0p26" \
  --candidate edge_bitcount_seed6923/denoise_t0p32="$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6923_eval_v1/denoise_t0p32" \
  --candidate edgebit_prior_noiselevel_pool/pool="$BEST_POOL" \
  --candidate low_largest_joint/softgate_f0p5_t0p6="$ROOT/generated_joint_refiner_eval_2_5_bitcount_data_v1/softgate_f0p5_t0p6" \
  --required-groups old_sparse_surface_lowthr,edge_bitcount_seed6922,edge_bitcount_seed6923,edgebit_prior_noiselevel_pool,low_largest_joint \
  --combo-size 5 --total-count 64 \
  --count-range old_sparse_surface_lowthr=4:4 \
  --count-range edge_bitcount_seed6922=18:18 \
  --count-range edge_bitcount_seed6923=8:8 \
  --count-range edgebit_prior_noiselevel_pool=24:24 \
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
  --output-dir "$SELECT_PENALTY_ROOT" \
  --variant policy_v5_2_5_nohard_noiselevel_pool64_sample_penalty_w0005_v1 \
  --top-k 16 --random-starts 24 --max-passes 96 \
  --preview-count 32 --panel 190 --thumb-width 300 --max-points 80000 \
  --seed 8903

"$PY" - <<'PY'
import json
from pathlib import Path

root = Path("/root/autodl-tmp/mc_build_data/v100")
names = [
    "generated_policy_applied_2_5_v5_tool_nohard_pool64_fixed_v1",
    "generated_policy_applied_2_5_v5_tool_nohard_pool64_sample_penalty_w0005_v1",
    "generated_policy_applied_2_5_v5_tool_nohard_noiselevel_pool64_fixed_v1",
    "generated_policy_applied_2_5_v5_tool_nohard_noiselevel_pool64_sample_penalty_w0005_v1",
]
for name in names:
    path = root / name / "summary_all.json"
    print(f"--- {name}")
    if path.exists():
        print(json.dumps(json.loads(path.read_text(encoding="utf-8")), ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print("missing")
PY

echo "[$(date -Is)] done noise-level denoise transformer experiment"
