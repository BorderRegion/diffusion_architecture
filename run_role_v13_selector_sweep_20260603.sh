#!/usr/bin/env bash
set -euo pipefail

cd /root/litai
export PYTHONPATH=/root/litai

BASE=/root/autodl-tmp/mc_build_data/v100
RUN=$BASE/role_token_hier_pipeline_8to16_coarsepool_v13_soft_20260603
OUT=$BASE/role_token_hier_pipeline_8to16_coarsepool_v13_selector_sweep_20260603
PY=/root/miniconda3/bin/python

mkdir -p "$OUT"

styles=(house treehouse tower castle bridge floating)
sources=()
for style in "${styles[@]}"; do
  for dilate in 1 2; do
    sources+=(--source "${style}/support${dilate}_softpool_anchor=$RUN/fine_all_pool6_target3_anchorclean_samples/sample_${style}_support${dilate}_fine_all_pool6_target3_anchor1_all")
  done
done

"$PY" -m mc_preprocess.sweep_creative_selector \
  "${sources[@]}" \
  --output-dir "$OUT" \
  --count 48 \
  --max-per-source 6 \
  --max-per-group-index 1 \
  --novelty-bins 5 \
  --max-per-novelty-bin 8 \
  --allow-unsafe-fallback \
  --min-lcr 0.90 \
  --min-fill 0.012 \
  --max-fill 0.36 \
  --max-accidental-hole 0.006 \
  --max-facade-hole 0.008 \
  --max-local-gap 0.08 \
  --max-broken-surface 0.08 \
  --max-components-list "10,8,6,5,4.5,4,3.5" \
  --component-weight-list "0.08,0.25,0.5,0.9,1.4,2.0,3.0" \
  --lcr-weight-list "60,90,120,180" \
  --non-box-weight-list "4.8,5.5,6.5" \
  > "$OUT/sweep.log" 2>&1

tail -n 30 "$OUT/sweep.log"
