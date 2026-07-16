#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/root/litai}"
PY="${PY:-/root/miniconda3/bin/python}"
ROOT="${ROOT:-/root/autodl-tmp/mc_build_data/v100}"
DATA="${DATA:-$ROOT/patch64_hq_nowarn_aug10k_v1_occmat512}"
JOINT_REF="${JOINT_REF:-$ROOT/factorized64_hq_nowarn_joint_cellpattern_f2_to_f1_v1/checkpoint_best_softgate_iou.pt}"
BASE_DENOISE_REF="${BASE_DENOISE_REF:-$ROOT/factorized64_hq_nowarn_denoise_transformer_f2_to_f1_sparse25_surface_v1/checkpoint_best_iou.pt}"
SAMPLE_ROOT="${SAMPLE_ROOT:-$ROOT/patch64_hq_nowarn_f2_layout_edgebit_quality_rerank_samples_v1}"
TRAIN_ROOT="${TRAIN_ROOT:-$ROOT/factorized64_hq_nowarn_denoise_transformer_qrerank_pseudo_v1}"
EVAL_ROOT="${EVAL_ROOT:-$ROOT/generated_sparse_surface_2_5_edgebit_qrerank_aware_eval_v1}"
MERGE_ROOT="${MERGE_ROOT:-$ROOT/generated_sparse_surface_2_5_edgebit_qrerank_aware_merged_v1}"
SELECT_ROOT="${SELECT_ROOT:-$ROOT/generated_policy_applied_2_5_v5_tool_nohard_qrerank_aware_select_v1}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"

SEEDS="${SEEDS:-8121 8131 8141 8151}"
COUNT="${COUNT:-32}"
CANDIDATE_COUNT="${CANDIDATE_COUNT:-128}"
TOP_VARIANTS="${TOP_VARIANTS:-3}"
THRESHOLDS="${THRESHOLDS:-0.08,0.10,0.12,0.14,0.16,0.18,0.20,0.22,0.24,0.26,0.28,0.30,0.34,0.38,0.42,0.46,0.50}"

mkdir -p "$TRAIN_ROOT" "$EVAL_ROOT" "$MERGE_ROOT" "$SELECT_ROOT" "$LOG_DIR"
cd "$REPO"

echo "[$(date -Is)] start qrerank-aware denoise pseudo-target fine-tune"
nvidia-smi || true

for path in "$DATA/patch_manifest.jsonl" "$DATA/shard_manifest.jsonl" "$JOINT_REF" "$BASE_DENOISE_REF"; do
  if [ ! -e "$path" ]; then
    echo "missing required path: $path" >&2
    exit 2
  fi
done

PYTHONPATH="$REPO" "$PY" -m py_compile \
  mc_preprocess/train_autoencoder.py \
  mc_preprocess/train_factorized_denoise_transformer_refiner.py \
  mc_preprocess/evaluate_generated_denoise_refiner.py \
  mc_preprocess/mix_generated_samples.py \
  mc_preprocess/select_decode_samples.py

PSEUDO_ARGS=()
for seed in $SEEDS; do
  sample_npz="$SAMPLE_ROOT/2_5pct-medium-tall-layout-edgebit-qrerank-temp075-cfg1.0-seed${seed}-count${COUNT}-cand${CANDIDATE_COUNT}/samples.npz"
  if [ ! -f "$sample_npz" ]; then
    echo "missing raw qrerank pseudo samples: $sample_npz" >&2
    exit 3
  fi
  PSEUDO_ARGS+=(--pseudo-samples "$sample_npz")
done

if [ -f "$TRAIN_ROOT/checkpoint_last.pt" ]; then
  echo "[$(date -Is)] reuse qrerank-aware train checkpoint: $TRAIN_ROOT/checkpoint_last.pt"
else
  echo "[$(date -Is)] train qrerank-aware denoise refiner"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.train_factorized_denoise_transformer_refiner "$DATA" \
    --output-dir "$TRAIN_ROOT" \
    --joint-refiner "$JOINT_REF" \
    --input-factor 2 --target-factor 1 \
    --steps 1200 --batch-size 8 --workers 4 --cache-shards 4 \
    --base-channels 96 --conv-blocks 2 --axial-blocks 2 --heads 4 --coord-channels \
    --input-noise-std 0.01 --input-dropout-prob 0.005 \
    --lr 2e-5 --weight-decay 1e-4 \
    --pos-weight 1.2 --dice-weight 0.45 --inactive-weight 0.35 \
    --fill-loss-weight 0.8 --surface-loss-weight 0.02 --surface-ratio-loss-weight 1.0 \
    --fill-bucket 2_5pct --crop-kind whole_padded --footprint-bucket medium --height-bucket tall \
    --resume "$BASE_DENOISE_REF" --resume-model-only \
    "${PSEUDO_ARGS[@]}" --pseudo-repeat 3 \
    --amp --seed 8521 --log-every 25 --val-every 200 --val-batches 4 \
    --val-thresholds "0.10,0.14,0.18,0.22,0.26,0.30,0.38,0.46,0.50" \
    --save-every 600 \
    2>&1 | tee "$LOG_DIR/qrerank_aware_denoise_train.log"
fi

MODEL_REF="$TRAIN_ROOT/checkpoint_last.pt"
if [ ! -f "$MODEL_REF" ]; then
  echo "training did not produce $MODEL_REF" >&2
  exit 4
fi

for seed in $SEEDS; do
  sample_npz="$SAMPLE_ROOT/2_5pct-medium-tall-layout-edgebit-qrerank-temp075-cfg1.0-seed${seed}-count${COUNT}-cand${CANDIDATE_COUNT}/samples.npz"
  out="$EVAL_ROOT/last_seed${seed}"
  if [ -f "$out/summary_all.json" ]; then
    echo "[$(date -Is)] reuse eval seed $seed"
    continue
  fi
  echo "[$(date -Is)] evaluate qrerank-aware refiner seed $seed"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.evaluate_generated_denoise_refiner "$sample_npz" \
    --output-dir "$out" \
    --joint-refiner "$JOINT_REF" \
    --denoise-refiner "$MODEL_REF" \
    --input-factor 2 --patch-size 64 \
    --thresholds "$THRESHOLDS" \
    --sample-batch-size 4 --preview-count 8 \
    --panel 190 --thumb-width 300 --max-points 80000 \
    --save-coarse \
    --seed "$((seed + 2600))"
done

echo "[$(date -Is)] score qrerank-aware variants"
PYTHONPATH="$REPO" "$PY" - "$EVAL_ROOT" "$SEEDS" "$TOP_VARIANTS" <<'PY'
import json
import sys
from pathlib import Path

from mc_preprocess.calibrate_decode_variants import check_constraints, score_row

eval_root = Path(sys.argv[1])
seeds = sys.argv[2].split()
top_n = int(sys.argv[3])
target = {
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
constraints = {
    "fill_ratio": (0.028, 0.033),
    "surface_ratio": (0.86, 0.89),
    "bbox_fill_ratio": (0.225, 0.25),
    "height_envelope_void_ratio": (0.49, 0.54),
    "component_count": (4.0, 14.0),
    "largest_component_ratio": (0.986, 0.996),
}

by_variant = {}
for seed in seeds:
    rows = json.loads((eval_root / f"last_seed{seed}" / "summary_all.json").read_text(encoding="utf-8"))
    for row in rows:
        by_variant.setdefault(str(row["variant"]), []).append(row)

scored = []
for variant, rows in sorted(by_variant.items()):
    avg = {}
    for key in sorted(set(target) | set(constraints)):
        vals = [float(row[key]) for row in rows if key in row and row[key] is not None]
        if vals:
            avg[key] = sum(vals) / len(vals)
    score, _parts = score_row(avg, target, weights)
    ok, failures = check_constraints(avg, constraints)
    scored.append(
        {
            "variant": variant,
            "score": float(score),
            "constraints_ok": bool(ok),
            "constraint_failures": failures,
            "count": len(rows),
            **avg,
        }
    )

scored.sort(key=lambda row: (not row["constraints_ok"], float(row["score"])))
(eval_root / "qrerank_aware_variant_scores.json").write_text(json.dumps(scored, indent=2, sort_keys=True) + "\n")
top = scored[:max(1, top_n)]
(eval_root / "top_variants.txt").write_text("\n".join(row["variant"] for row in top) + "\n")
print(json.dumps(top, indent=2, sort_keys=True))
PY

while read -r variant; do
  [ -n "$variant" ] || continue
  args=()
  for seed in $SEEDS; do
    path="$EVAL_ROOT/last_seed${seed}/${variant}/samples.npz"
    if [ -f "$path" ]; then
      args+=(--input "seed${seed}=$path")
    fi
  done
  if [ "${#args[@]}" -eq 0 ]; then
    echo "no inputs for $variant" >&2
    exit 5
  fi
  out_variant="pool_qaware_${variant}"
  if [ -f "$MERGE_ROOT/$out_variant/samples.npz" ]; then
    echo "[$(date -Is)] reuse merged $out_variant"
  else
    echo "[$(date -Is)] merge $variant"
    PYTHONPATH="$REPO" "$PY" -m mc_preprocess.mix_generated_samples "${args[@]}" \
      --output-dir "$MERGE_ROOT" \
      --variant "$out_variant" \
      --preview-count 16 --panel 190 --thumb-width 300 --max-points 80000 \
      --seed 8621
  fi
done < "$EVAL_ROOT/top_variants.txt"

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
COMMON_SAMPLE_PENALTY=(
  --sample-penalty-constraint fill_ratio=0.018:0.048
  --sample-penalty-constraint surface_ratio=0.80:0.97
  --sample-penalty-constraint interior_ratio=0.03:0.25
  --sample-penalty-constraint bbox_fill_ratio=0.14:0.38
  --sample-penalty-constraint height_envelope_void_ratio=0.35:0.75
  --sample-penalty-constraint component_count=2:20
  --sample-penalty-constraint largest_component_ratio=0.88:0.9995
)
COMMON_WEIGHTS="fill_ratio=4.0,surface_ratio=2.0,interior_ratio=1.5,bbox_fill_ratio=1.0,height_envelope_void_ratio=0.75,component_count=0.4,largest_component_ratio=2.0"

run_select_case() {
  local tag="$1"
  local refined_variant="$2"
  local nohard_count="$3"
  local raw_count="$4"
  local refined_count="$5"
  local out="$SELECT_ROOT/$tag"
  echo "[$(date -Is)] select $tag refined=$refined_variant nohard=$nohard_count raw=$raw_count qaware=$refined_count"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.select_decode_samples \
    --candidate "old_sparse_surface_lowthr/denoise_t0p2=$ROOT/generated_denoise_sparse25_surface_best_lowthr_eval_2_5_bitcount_data_v1/denoise_t0p2" \
    --candidate "edge_bitcount_seed6922/denoise_t0p26=$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6922_eval_v1/denoise_t0p26" \
    --candidate "edge_bitcount_seed6923/denoise_t0p32=$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6923_eval_v1/denoise_t0p32" \
    --candidate "edgebit_prior_nohard_pool/pool_denoise_t0p34=$ROOT/generated_sparse_surface_2_5_edgebit_prior_fresh_nohard_sweep_merged_v1/pool_denoise_t0p34" \
    --candidate "edgebit_qrerank_raw/pool_raw_qrerank=$ROOT/generated_sparse_surface_2_5_edgebit_quality_rerank_raw_merged_v1/pool_raw_qrerank" \
    --candidate "edgebit_qrerank_qaware/pool_${refined_variant}=$MERGE_ROOT/pool_${refined_variant}" \
    --candidate "low_largest_joint/softgate_f0p5_t0p6=$ROOT/generated_joint_refiner_eval_2_5_bitcount_data_v1/softgate_f0p5_t0p6" \
    --required-groups old_sparse_surface_lowthr,edge_bitcount_seed6922,edge_bitcount_seed6923,edgebit_prior_nohard_pool,edgebit_qrerank_raw,edgebit_qrerank_qaware,low_largest_joint \
    --combo-size 7 --total-count 64 \
    --count-range old_sparse_surface_lowthr=4:4 \
    --count-range edge_bitcount_seed6922=18:18 \
    --count-range edge_bitcount_seed6923=8:8 \
    --count-range edgebit_prior_nohard_pool="${nohard_count}:${nohard_count}" \
    --count-range edgebit_qrerank_raw="${raw_count}:${raw_count}" \
    --count-range edgebit_qrerank_qaware="${refined_count}:${refined_count}" \
    --count-range low_largest_joint=10:10 \
    "${COMMON_TARGETS[@]}" --weights "$COMMON_WEIGHTS" "${COMMON_CONSTRAINTS[@]}" \
    "${COMMON_SAMPLE_PENALTY[@]}" --sample-penalty-weight 0.002 --primary-score-ceiling 0.0028 \
    --output-dir "$out" --variant "$tag" \
    --top-k 4 --random-starts 6 --max-passes 64 \
    --preview-count 16 --panel 190 --thumb-width 300 --max-points 80000 \
    --seed 8622
}

case_idx=0
while read -r variant; do
  [ -n "$variant" ] || continue
  refined_variant="qaware_${variant}"
  run_select_case "qaware_${case_idx}_q4" "$refined_variant" 9 11 4
  run_select_case "qaware_${case_idx}_q8" "$refined_variant" 7 9 8
  run_select_case "qaware_${case_idx}_q12" "$refined_variant" 5 7 12
  case_idx=$((case_idx + 1))
done < "$EVAL_ROOT/top_variants.txt"

PYTHONPATH="$REPO" "$PY" - "$SELECT_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for path in sorted(root.glob("*/summary_all.json")):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data:
        row = dict(data[0])
        row["run"] = path.parent.name
        rows.append(row)
rows.sort(key=lambda row: (float(row.get("score", 1e9)), float(row.get("sample_penalty", 1e9))))
(root / "summary_all_runs.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
print(json.dumps(rows, indent=2, sort_keys=True))
PY

echo "[$(date -Is)] done qrerank-aware denoise pseudo-target fine-tune"
