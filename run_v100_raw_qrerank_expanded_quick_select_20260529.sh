#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/root/litai}"
PY="${PY:-/root/miniconda3/bin/python}"
ROOT="${ROOT:-/root/autodl-tmp/mc_build_data/v100}"
MERGE_ROOT="${MERGE_ROOT:-$ROOT/generated_sparse_surface_2_5_edgebit_quality_rerank_raw_expanded_merged_v1}"
SELECT_ROOT="${SELECT_ROOT:-$ROOT/generated_policy_applied_2_5_v5_tool_nohard_quality_rerank_raw_expanded_quick_scoreceil_v1}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"

mkdir -p "$SELECT_ROOT" "$LOG_DIR"
cd "$REPO"

echo "[$(date -Is)] start raw qrerank expanded quick selectors"
PYTHONPATH="$REPO" "$PY" -m py_compile mc_preprocess/select_decode_samples.py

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

run_case() {
  local tag="$1"
  local nohard="$2"
  local t075="$3"
  local t065="$4"
  local t085="$5"
  local ceiling="$6"
  local penalty_weight="$7"
  local seed="$8"
  local out="$SELECT_ROOT/$tag"

  local variable_total=$((nohard + t075 + t065 + t085))
  if [ "$variable_total" -ne 24 ]; then
    echo "invalid counts for $tag: variable total must be 24, got $variable_total" >&2
    exit 3
  fi

  local candidates=(
    --candidate "old_sparse_surface_lowthr/denoise_t0p2=$ROOT/generated_denoise_sparse25_surface_best_lowthr_eval_2_5_bitcount_data_v1/denoise_t0p2"
    --candidate "edge_bitcount_seed6922/denoise_t0p26=$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6922_eval_v1/denoise_t0p26"
    --candidate "edge_bitcount_seed6923/denoise_t0p32=$ROOT/generated_sparse_surface_2_5_edge_bitcount_seed6923_eval_v1/denoise_t0p32"
    --candidate "low_largest_joint/softgate_f0p5_t0p6=$ROOT/generated_joint_refiner_eval_2_5_bitcount_data_v1/softgate_f0p5_t0p6"
  )
  local required="old_sparse_surface_lowthr,edge_bitcount_seed6922,edge_bitcount_seed6923,low_largest_joint"
  local combo=4
  local ranges=(
    --count-range old_sparse_surface_lowthr=4:4
    --count-range edge_bitcount_seed6922=18:18
    --count-range edge_bitcount_seed6923=8:8
    --count-range low_largest_joint=10:10
  )

  if [ "$nohard" -gt 0 ]; then
    candidates+=(--candidate "edgebit_prior_nohard_pool/pool_denoise_t0p34=$ROOT/generated_sparse_surface_2_5_edgebit_prior_fresh_nohard_sweep_merged_v1/pool_denoise_t0p34")
    required="$required,edgebit_prior_nohard_pool"
    combo=$((combo + 1))
    ranges+=(--count-range edgebit_prior_nohard_pool="${nohard}:${nohard}")
  fi
  if [ "$t075" -gt 0 ]; then
    candidates+=(--candidate "edgebit_qrerank_raw_t075/pool_raw_qrerank_t075_expanded=$MERGE_ROOT/pool_raw_qrerank_t075_expanded")
    required="$required,edgebit_qrerank_raw_t075"
    combo=$((combo + 1))
    ranges+=(--count-range edgebit_qrerank_raw_t075="${t075}:${t075}")
  fi
  if [ "$t065" -gt 0 ]; then
    candidates+=(--candidate "edgebit_qrerank_raw_t065/pool_raw_qrerank_t065=$MERGE_ROOT/pool_raw_qrerank_t065")
    required="$required,edgebit_qrerank_raw_t065"
    combo=$((combo + 1))
    ranges+=(--count-range edgebit_qrerank_raw_t065="${t065}:${t065}")
  fi
  if [ "$t085" -gt 0 ]; then
    candidates+=(--candidate "edgebit_qrerank_raw_t085/pool_raw_qrerank_t085=$MERGE_ROOT/pool_raw_qrerank_t085")
    required="$required,edgebit_qrerank_raw_t085"
    combo=$((combo + 1))
    ranges+=(--count-range edgebit_qrerank_raw_t085="${t085}:${t085}")
  fi

  echo "[$(date -Is)] quick select $tag nohard=$nohard t075=$t075 t065=$t065 t085=$t085 ceiling=$ceiling sample_penalty_weight=$penalty_weight seed=$seed"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.select_decode_samples \
    "${candidates[@]}" \
    --required-groups "$required" --combo-size "$combo" --total-count 64 \
    "${ranges[@]}" \
    "${COMMON_TARGETS[@]}" --weights "$COMMON_WEIGHTS" "${COMMON_CONSTRAINTS[@]}" \
    "${COMMON_SAMPLE_PENALTY[@]}" \
    --sample-penalty-weight "$penalty_weight" \
    --primary-score-ceiling "$ceiling" \
    --output-dir "$out" \
    --variant "policy_v5_2_5_nohard_qrerank_raw_expand_quick_${tag}" \
    --top-k 5 --random-starts 4 --max-passes 40 \
    --preview-count 24 --panel 190 --thumb-width 300 --max-points 80000 \
    --seed "$seed"
}

run_case t07515_nohard9_w002 9 15 0 0 0.0028 0.002 8921 2>&1 | tee "$LOG_DIR/raw_qrerank_expand_quick_t07515_nohard9_w002.log"
run_case t07517_nohard7_w01 7 17 0 0 0.0028 0.01 8923 2>&1 | tee "$LOG_DIR/raw_qrerank_expand_quick_t07517_nohard7_w01.log"
run_case mix_t07512_t0654_t0854_nohard4_w002 4 12 4 4 0.0028 0.002 8925 2>&1 | tee "$LOG_DIR/raw_qrerank_expand_quick_mix_12_4_4_4_w002.log"
run_case mix_t07510_t0656_t0854_nohard4_w002 4 10 6 4 0.0028 0.002 8927 2>&1 | tee "$LOG_DIR/raw_qrerank_expand_quick_mix_10_6_4_4_w002.log"
run_case mix_t07514_t0654_t0852_nohard4_w005 4 14 4 2 0.0028 0.005 8929 2>&1 | tee "$LOG_DIR/raw_qrerank_expand_quick_mix_14_4_2_4_w005.log"
run_case mix_t0758_t0658_t0858_nohard0_w005 0 8 8 8 0.0028 0.005 8931 2>&1 | tee "$LOG_DIR/raw_qrerank_expand_quick_mix_8_8_8_0_w005.log"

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
by_penalty_under_v6_balanced = sorted(
    [row for row in rows if float(row.get("score", 1e9)) <= 0.0016870654277601931],
    key=lambda row: (float(row.get("sample_penalty", 1e9)), float(row.get("score", 1e9))),
)
(root / "summary_all_runs.json").write_text(json.dumps(by_score, indent=2, sort_keys=True) + "\n")
(root / "summary_under_v6_balanced_by_penalty.json").write_text(json.dumps(by_penalty_under_v6_balanced, indent=2, sort_keys=True) + "\n")
print(json.dumps({"by_score": by_score, "under_v6_balanced_by_penalty": by_penalty_under_v6_balanced}, sort_keys=True))
PY

echo "[$(date -Is)] done raw qrerank expanded quick selectors"
