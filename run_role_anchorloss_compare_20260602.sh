#!/usr/bin/env bash
set -euo pipefail

cd /root/litai
export PYTHONPATH=/root/litai

BASE=/root/autodl-tmp/mc_build_data/v100
ROOT=$BASE/role_token_hier_pipeline_8to16_anchorloss_v1_compare_20260602
COARSE=$BASE/role_token_masked_transformer_coarse8_fast_v1_20260602/checkpoint_best_nll.pt
REFINER=$BASE/role_token_hier_refiner_8to16_anchorloss_v1_20260602/checkpoint_best_nll.pt
MATVOCAB=$BASE/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_f2f4f8_20260530_occmat512/material_vocab_512.json
PY=/root/miniconda3/bin/python

mkdir -p "$ROOT"

styles=(house treehouse tower castle bridge floating)
spaces=(coarse fine)

for space in "${spaces[@]}"; do
  SAMPLE_ROOT="$ROOT/${space}_support_samples"
  ANCHOR_ROOT="$ROOT/${space}_support_anchorclean_samples"
  mkdir -p "$SAMPLE_ROOT" "$ANCHOR_ROOT"

  for style in "${styles[@]}"; do
    for dilate in 1 2; do
      seed=$((10000 + dilate * 100 + ${#style}))
      sample_dir="$SAMPLE_ROOT/sample_${style}_support${dilate}_${space}_c1p0_r1p2"
      anchor_dir="$ANCHOR_ROOT/sample_${style}_support${dilate}_${space}_anchor1_all"

      echo "[$(date '+%F %T')] sample space=$space style=$style support=$dilate seed=$seed"
      if [ ! -s "$sample_dir/summary.json" ]; then
        "$PY" -m mc_preprocess.sample_role_token_hier_pipeline \
          --coarse-checkpoint "$COARSE" \
          --refiner-checkpoint "$REFINER" \
          --output-dir "$sample_dir" \
          --style "$style" \
          --count 48 \
          --patch-size 64 \
          --coarse-steps 8 \
          --refine-steps 12 \
          --coarse-temperature 0.85 \
          --refine-temperature 0.90 \
          --coarse-top-k 6 \
          --refine-top-k 8 \
          --coarse-top-p 0.92 \
          --refine-top-p 0.95 \
          --coarse-cfg-scale 1.0 \
          --refine-cfg-scale 1.2 \
          --coarse-min-mask-ratio 0.0 \
          --refine-min-mask-ratio 0.0 \
          --lock-outside-coarse-support \
          --coarse-support-dilate "$dilate" \
          --support-dilate-space "$space" \
          --sample \
          --batch-size 8 \
          --render-count 4 \
          --panel 560 \
          --thumb-width 900 \
          --seed "$seed" \
          --device cuda
      fi

      echo "[$(date '+%F %T')] anchor-clean space=$space style=$style support=$dilate"
      if [ ! -s "$anchor_dir/summary.json" ]; then
        "$PY" -m mc_preprocess.postprocess_role_token_anchors \
          "$sample_dir" \
          --output-dir "$anchor_dir" \
          --patch-size 64 \
          --anchor-mode all \
          --anchor-dilate 1 \
          --min-component-tokens 0 \
          --render-count 4 \
          --panel 560 \
          --thumb-width 900 \
          --seed "$seed"
      fi
    done
  done

  raw_sources=()
  anchor_sources=()
  for style in "${styles[@]}"; do
    for dilate in 1 2; do
      raw_sources+=(--source "${style}/support${dilate}_${space}=$SAMPLE_ROOT/sample_${style}_support${dilate}_${space}_c1p0_r1p2")
      anchor_sources+=(--source "${style}/support${dilate}_${space}_anchor=$ANCHOR_ROOT/sample_${style}_support${dilate}_${space}_anchor1_all")
    done
  done

  RAW_SEL="$ROOT/${space}_support_global_selected"
  ANCHOR_SEL="$ROOT/${space}_support_anchorclean_global_selected"

  echo "[$(date '+%F %T')] selector raw space=$space"
  if [ ! -s "$RAW_SEL/summary.json" ]; then
    "$PY" -m mc_preprocess.select_creative_global_samples \
      "${raw_sources[@]}" \
      --output-dir "$RAW_SEL" \
      --count 48 \
      --max-per-source 6 \
      --max-per-group-index 1 \
      --novelty-bins 5 \
      --max-per-novelty-bin 8 \
      --allow-unsafe-fallback \
      --min-lcr 0.9 \
      --min-fill 0.012 \
      --max-fill 0.36 \
      --max-accidental-hole 0.006 \
      --max-facade-hole 0.008 \
      --max-local-gap 0.08 \
      --max-broken-surface 0.08 \
      --max-components 24.0 \
      --non-box-weight 5.5 \
      --creative-weight 3.2 \
      --component-weight 0.08 \
      --material-vocab "$MATVOCAB" \
      --palette-style presentation \
      --render-count 24 \
      --panel 720 \
      --thumb-width 1120 \
      --color-mode hybrid \
      --diagnostics full \
      --seed 10721
  fi

  echo "[$(date '+%F %T')] selector anchor-clean space=$space"
  if [ ! -s "$ANCHOR_SEL/summary.json" ]; then
    "$PY" -m mc_preprocess.select_creative_global_samples \
      "${anchor_sources[@]}" \
      --output-dir "$ANCHOR_SEL" \
      --count 48 \
      --max-per-source 6 \
      --max-per-group-index 1 \
      --novelty-bins 5 \
      --max-per-novelty-bin 8 \
      --allow-unsafe-fallback \
      --min-lcr 0.9 \
      --min-fill 0.012 \
      --max-fill 0.36 \
      --max-accidental-hole 0.006 \
      --max-facade-hole 0.008 \
      --max-local-gap 0.08 \
      --max-broken-surface 0.08 \
      --max-components 10.0 \
      --non-box-weight 5.5 \
      --creative-weight 3.2 \
      --component-weight 0.08 \
      --material-vocab "$MATVOCAB" \
      --palette-style presentation \
      --render-count 24 \
      --panel 720 \
      --thumb-width 1120 \
      --color-mode hybrid \
      --diagnostics full \
      --seed 10722
  fi
done

"$PY" - <<'PY'
import json
from pathlib import Path

root = Path("/root/autodl-tmp/mc_build_data/v100/role_token_hier_pipeline_8to16_anchorloss_v1_compare_20260602")
keys = [
    "fill_ratio",
    "largest_component_ratio",
    "component_count",
    "accidental_hole_score",
    "facade_hole_ratio",
    "local_surface_gap_score",
    "broken_surface_score",
    "non_box_score",
    "creative_structure_score",
    "tower_score",
    "architectural_role_ratio",
    "occupied_role_entropy",
]
for path in sorted(root.glob("*global_selected/summary.json")):
    data = json.loads(path.read_text(encoding="utf-8"))
    avg = data.get("average", {})
    print("\n" + path.parent.name)
    print("count", data.get("count"), "candidate", data.get("candidate_count"), "safe", data.get("safe_candidate_count"))
    print("selected_counts", data.get("selected_counts"))
    print({key: avg.get(key) for key in keys})
PY

echo "[$(date '+%F %T')] done compare"
