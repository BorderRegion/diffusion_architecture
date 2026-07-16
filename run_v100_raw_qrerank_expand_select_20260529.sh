#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/root/litai}"
PY="${PY:-/root/miniconda3/bin/python}"
ROOT="${ROOT:-/root/autodl-tmp/mc_build_data/v100}"
DATA="${DATA:-$ROOT/patch64_hq_nowarn_aug10k_v1_occmat512}"
PRIOR="${PRIOR:-$ROOT/patch64_hq_nowarn_f2_layout_edge_bitcount_maskgit_prior_oracle_v1/checkpoint_best_nll.pt}"
REF_F1="${REF_F1:-$ROOT/factorized64_hq_nowarn_cellpattern_f2_to_f1_v1/checkpoint_best_iou.pt}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"

OLD_SAMPLE_ROOT="${OLD_SAMPLE_ROOT:-$ROOT/patch64_hq_nowarn_f2_layout_edgebit_quality_rerank_samples_v1}"
SAMPLE_ROOT="${SAMPLE_ROOT:-$ROOT/patch64_hq_nowarn_f2_layout_edgebit_quality_rerank_samples_expanded_v1}"
MERGE_ROOT="${MERGE_ROOT:-$ROOT/generated_sparse_surface_2_5_edgebit_quality_rerank_raw_expanded_merged_v1}"
SELECT_ROOT="${SELECT_ROOT:-$ROOT/generated_policy_applied_2_5_v5_tool_nohard_quality_rerank_raw_expanded_scoreceil_v1}"

OLD_T075_SEEDS="${OLD_T075_SEEDS:-8121 8131 8141 8151}"
NEW_T075_SEEDS="${NEW_T075_SEEDS:-8721 8731 8741 8751}"
T065_SEEDS="${T065_SEEDS:-8761 8771}"
T085_SEEDS="${T085_SEEDS:-8781 8791}"
COUNT="${COUNT:-32}"
CANDIDATE_COUNT="${CANDIDATE_COUNT:-192}"

mkdir -p "$SAMPLE_ROOT" "$MERGE_ROOT" "$SELECT_ROOT" "$LOG_DIR"
cd "$REPO"

echo "[$(date -Is)] start raw qrerank expanded pool + score-ceiling selector"
nvidia-smi || true

for path in "$DATA/patch_manifest.jsonl" "$DATA/shard_manifest.jsonl" "$PRIOR" "$REF_F1"; do
  if [ ! -e "$path" ]; then
    echo "missing required path: $path" >&2
    exit 2
  fi
done

PYTHONPATH="$REPO" "$PY" -m py_compile \
  mc_preprocess/sample_factorized_layout_masked_token_pipeline.py \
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

temp_tag() {
  local temp="$1"
  printf '%s' "$temp" | tr -d '.'
}

sample_seed() {
  local temp="$1"
  local seed="$2"
  local tag
  tag="$(temp_tag "$temp")"
  local out="$SAMPLE_ROOT/2_5pct-medium-tall-layout-edgebit-qrerank-temp${tag}-cfg1.0-seed${seed}-count${COUNT}-cand${CANDIDATE_COUNT}"
  if [ -f "$out/samples.npz" ]; then
    echo "[$(date -Is)] reuse expanded raw qrerank temp=$temp seed=$seed: $out"
    return 0
  fi
  echo "[$(date -Is)] sample expanded raw qrerank temp=$temp seed=$seed count=$COUNT candidates=$CANDIDATE_COUNT"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.sample_factorized_layout_masked_token_pipeline "$DATA" \
    --output-dir "$out" \
    --layout-masked-token-prior-checkpoint "$PRIOR" \
    --refiner-f1 "$REF_F1" \
    --count "$COUNT" --candidate-count "$CANDIDATE_COUNT" --sample-batch-size 2 \
    --fill-bucket 2_5pct --crop-kind whole_padded --footprint-bucket medium --height-bucket tall \
    --temperature "$temp" --top-k 40 --top-p 0.9 --sample-steps 40 --keep-schedule cosine \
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

for seed in $NEW_T075_SEEDS; do
  sample_seed 0.75 "$seed" 2>&1 | tee "$LOG_DIR/raw_qrerank_expand_sample_t075_seed${seed}.log"
done
for seed in $T065_SEEDS; do
  sample_seed 0.65 "$seed" 2>&1 | tee "$LOG_DIR/raw_qrerank_expand_sample_t065_seed${seed}.log"
done
for seed in $T085_SEEDS; do
  sample_seed 0.85 "$seed" 2>&1 | tee "$LOG_DIR/raw_qrerank_expand_sample_t085_seed${seed}.log"
done

merge_pool() {
  local variant="$1"
  shift
  local args=()
  for spec in "$@"; do
    local label="${spec%%=*}"
    local path="${spec#*=}"
    if [ ! -f "$path" ]; then
      echo "missing raw qrerank pool input for $variant: $path" >&2
      exit 3
    fi
    args+=(--input "$label=$path")
  done
  echo "[$(date -Is)] merge $variant inputs=${#args[@]}"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.mix_generated_samples "${args[@]}" \
    --output-dir "$MERGE_ROOT" \
    --variant "$variant" \
    --preview-count 24 --panel 190 --thumb-width 300 --max-points 80000 \
    --seed 8811
}

t075_inputs=()
for seed in $OLD_T075_SEEDS; do
  t075_inputs+=("old_t075_seed${seed}=$OLD_SAMPLE_ROOT/2_5pct-medium-tall-layout-edgebit-qrerank-temp075-cfg1.0-seed${seed}-count32-cand128/samples.npz")
done
for seed in $NEW_T075_SEEDS; do
  t075_inputs+=("new_t075_seed${seed}=$SAMPLE_ROOT/2_5pct-medium-tall-layout-edgebit-qrerank-temp075-cfg1.0-seed${seed}-count${COUNT}-cand${CANDIDATE_COUNT}/samples.npz")
done
merge_pool pool_raw_qrerank_t075_expanded "${t075_inputs[@]}" 2>&1 | tee "$LOG_DIR/raw_qrerank_expand_merge_t075.log"

t065_inputs=()
for seed in $T065_SEEDS; do
  t065_inputs+=("t065_seed${seed}=$SAMPLE_ROOT/2_5pct-medium-tall-layout-edgebit-qrerank-temp065-cfg1.0-seed${seed}-count${COUNT}-cand${CANDIDATE_COUNT}/samples.npz")
done
merge_pool pool_raw_qrerank_t065 "${t065_inputs[@]}" 2>&1 | tee "$LOG_DIR/raw_qrerank_expand_merge_t065.log"

t085_inputs=()
for seed in $T085_SEEDS; do
  t085_inputs+=("t085_seed${seed}=$SAMPLE_ROOT/2_5pct-medium-tall-layout-edgebit-qrerank-temp085-cfg1.0-seed${seed}-count${COUNT}-cand${CANDIDATE_COUNT}/samples.npz")
done
merge_pool pool_raw_qrerank_t085 "${t085_inputs[@]}" 2>&1 | tee "$LOG_DIR/raw_qrerank_expand_merge_t085.log"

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

run_selector() {
  local name="$1"
  local ceiling="$2"
  local penalty_weight="$3"
  local seed="$4"
  local out="$SELECT_ROOT/$name"
  echo "[$(date -Is)] select $name ceiling=$ceiling sample_penalty_weight=$penalty_weight seed=$seed"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.select_decode_samples \
    --candidate "old_sparse_surface_lowthr/denoise_t0p2=$ROOT/generated_denoise_sparse25_surface_best_lowthr_eval_2_5_bitcount_data_v1/denoise_t0p2" \
    --candidate "edge_bitcount_seed6922/denoise_t0p26=$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6922_eval_v1/denoise_t0p26" \
    --candidate "edge_bitcount_seed6923/denoise_t0p32=$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6923_eval_v1/denoise_t0p32" \
    --candidate "edgebit_prior_nohard_pool/pool_denoise_t0p34=$ROOT/generated_sparse_surface_2_5_edgebit_prior_fresh_nohard_sweep_merged_v1/pool_denoise_t0p34" \
    --candidate "edgebit_qrerank_raw_t075/pool_raw_qrerank_t075_expanded=$MERGE_ROOT/pool_raw_qrerank_t075_expanded" \
    --candidate "edgebit_qrerank_raw_t065/pool_raw_qrerank_t065=$MERGE_ROOT/pool_raw_qrerank_t065" \
    --candidate "edgebit_qrerank_raw_t085/pool_raw_qrerank_t085=$MERGE_ROOT/pool_raw_qrerank_t085" \
    --candidate "low_largest_joint/softgate_f0p5_t0p6=$ROOT/generated_joint_refiner_eval_2_5_bitcount_data_v1/softgate_f0p5_t0p6" \
    --required-groups old_sparse_surface_lowthr,edge_bitcount_seed6922,edge_bitcount_seed6923,edgebit_prior_nohard_pool,edgebit_qrerank_raw_t075,edgebit_qrerank_raw_t065,edgebit_qrerank_raw_t085,low_largest_joint \
    --combo-size 8 --total-count 64 \
    --count-range old_sparse_surface_lowthr=4:4 \
    --count-range edge_bitcount_seed6922=18:18 \
    --count-range edge_bitcount_seed6923=8:8 \
    --count-range edgebit_prior_nohard_pool=0:24 \
    --count-range edgebit_qrerank_raw_t075=0:24 \
    --count-range edgebit_qrerank_raw_t065=0:16 \
    --count-range edgebit_qrerank_raw_t085=0:16 \
    --count-range low_largest_joint=10:10 \
    "${COMMON_TARGETS[@]}" --weights "$COMMON_WEIGHTS" "${COMMON_CONSTRAINTS[@]}" \
    "${COMMON_SAMPLE_PENALTY[@]}" \
    --sample-penalty-weight "$penalty_weight" \
    --primary-score-ceiling "$ceiling" \
    --output-dir "$out" \
    --variant "policy_v5_2_5_nohard_qrerank_raw_expand_${name}" \
    --top-k 6 --random-starts 6 --max-passes 56 \
    --preview-count 24 --panel 190 --thumb-width 300 --max-points 80000 \
    --seed "$seed"
}

run_selector base0028_w002_s8821 0.0028 0.002 8821 2>&1 | tee "$LOG_DIR/raw_qrerank_expand_select_base0028_w002_s8821.log"
run_selector base0028_w005_s8823 0.0028 0.005 8823 2>&1 | tee "$LOG_DIR/raw_qrerank_expand_select_base0028_w005_s8823.log"
run_selector base0024_w002_s8825 0.0024 0.002 8825 2>&1 | tee "$LOG_DIR/raw_qrerank_expand_select_base0024_w002_s8825.log"
run_selector base0028_w01_s8827 0.0028 0.01 8827 2>&1 | tee "$LOG_DIR/raw_qrerank_expand_select_base0028_w01_s8827.log"

"$PY" - "$SELECT_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for path in sorted(root.glob("*/summary_all.json")):
    data = json.loads(path.read_text(encoding="utf-8"))
    for row in data:
        item = dict(row)
        item["run"] = path.parent.name
        report_path = path.parent / "selection_report.json"
        if report_path.exists():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            best = report.get("best") or {}
            item["counts"] = best.get("counts")
            item["combo"] = best.get("combo")
            item["selection_rank"] = best.get("selection_rank")
        rows.append(item)

by_score = sorted(rows, key=lambda row: (float(row.get("score", 1e9)), float(row.get("sample_penalty", 1e9))))
by_penalty_under_v6_score_best = sorted(
    [row for row in rows if float(row.get("score", 1e9)) <= 0.0013815120901768249],
    key=lambda row: (float(row.get("sample_penalty", 1e9)), float(row.get("score", 1e9))),
)
by_penalty_under_v6_balanced = sorted(
    [row for row in rows if float(row.get("score", 1e9)) <= 0.0016870654277601931],
    key=lambda row: (float(row.get("sample_penalty", 1e9)), float(row.get("score", 1e9))),
)
(root / "summary_all_runs.json").write_text(json.dumps(by_score, indent=2, sort_keys=True) + "\n")
(root / "summary_under_v6_score_best_by_penalty.json").write_text(json.dumps(by_penalty_under_v6_score_best, indent=2, sort_keys=True) + "\n")
(root / "summary_under_v6_balanced_by_penalty.json").write_text(json.dumps(by_penalty_under_v6_balanced, indent=2, sort_keys=True) + "\n")
print(json.dumps({
    "by_score": by_score,
    "under_v6_score_best_by_penalty": by_penalty_under_v6_score_best,
    "under_v6_balanced_by_penalty": by_penalty_under_v6_balanced,
}, sort_keys=True))
PY

echo "[$(date -Is)] done raw qrerank expanded pool + score-ceiling selector"
