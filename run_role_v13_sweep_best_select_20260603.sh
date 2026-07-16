#!/usr/bin/env bash
set -euo pipefail

cd /root/litai
export PYTHONPATH=/root/litai

BASE=/root/autodl-tmp/mc_build_data/v100
RUN=$BASE/role_token_hier_pipeline_8to16_coarsepool_v13_soft_20260603
OUT=$BASE/role_token_hier_pipeline_8to16_coarsepool_v13_sweep_best_selected_20260603
MATVOCAB=$BASE/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_f2f4f8_20260530_occmat512/material_vocab_512.json
PY=/root/miniconda3/bin/python

mkdir -p "$OUT"

styles=(house treehouse tower castle bridge floating)
sources=()
for style in "${styles[@]}"; do
  for dilate in 1 2; do
    sources+=(--source "${style}/support${dilate}_softpool_anchor=$RUN/fine_all_pool6_target3_anchorclean_samples/sample_${style}_support${dilate}_fine_all_pool6_target3_anchor1_all")
  done
done

"$PY" -m mc_preprocess.select_creative_global_samples \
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
  --max-components 6.0 \
  --non-box-weight 5.5 \
  --creative-weight 3.2 \
  --component-weight 0.08 \
  --lcr-weight 60.0 \
  --material-vocab "$MATVOCAB" \
  --palette-style presentation \
  --render-count 24 \
  --panel 720 \
  --thumb-width 1120 \
  --color-mode hybrid \
  --diagnostics full \
  --seed 14021 \
  > "$OUT/select.log" 2>&1

tail -n 20 "$OUT/select.log"
