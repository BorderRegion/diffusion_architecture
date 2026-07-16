#!/usr/bin/env bash
set -euo pipefail

PROJECT="${PROJECT:-/root/autodl-tmp/mc_preprocess_project}"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/mc_build_data/v100}"
PY="${PY:-/root/miniconda3/bin/python}"

PRIOR_DIR="$DATA_ROOT/latent_prior8_style_metrics_20k_20260531"
PRIOR_CKPT="$PRIOR_DIR/checkpoint_last.pt"
TRAIN_PID_FILE="$PRIOR_DIR/train.pid"
COARSE_LATENTS="$DATA_ROOT/latents_procedural_creative_80k_v2_vq_ft_hashsplit_v2_enriched_metrics_20260531"
FINE_EXPORT="$DATA_ROOT/latents_procedural_creative_80k_v2_vq_ld4_calibrated_v1_20260531"
COARSE_VQ="$DATA_ROOT/vqvae64_procedural_creative_80k_v2_ft_v1/checkpoint_last.pt"
FINE_VQ="$DATA_ROOT/vqvae64_procedural_creative_80k_v2_ld4_calibrated_v1_20260531/checkpoint_last.pt"
DETAIL_CKPT="$DATA_ROOT/latent_masked_detail_denoiser_8to16_style_metrics_probe_20260531/checkpoint_best_nll.pt"

COARSE_OUT="$DATA_ROOT/generated_latent_prior8_style_metrics_20k_pool64_20260531"
PIPE_OUT="$DATA_ROOT/generated_pipeline_style_metrics_20k_pool64_20260531"
SELECT_OUT="$DATA_ROOT/generated_pipeline_style_metrics_20k_selected_20260531"
COMPARE_OUT="$SELECT_OUT/structure_quality_compare"

wait_for_training() {
  if [[ -f "$TRAIN_PID_FILE" ]]; then
    local pid
    pid="$(cat "$TRAIN_PID_FILE")"
    while kill -0 "$pid" 2>/dev/null; do
      echo "waiting for prior training pid=$pid at $(date '+%F %T')"
      sleep 30
    done
  fi
  if [[ ! -f "$PRIOR_CKPT" ]]; then
    echo "missing prior checkpoint: $PRIOR_CKPT" >&2
    exit 1
  fi
}

sample_coarse() {
  local style="$1"
  local height="$2"
  local height_cv="$3"
  local overhang="$4"
  local seed="$5"
  local out="$COARSE_OUT/$style"
  mkdir -p "$out"
  "$PY" -m mc_preprocess.sample_latent_transformer "$COARSE_LATENTS" \
    --latent-dir "$COARSE_LATENTS" \
    --prior-checkpoint "$PRIOR_CKPT" \
    --vqvae-checkpoint "$COARSE_VQ" \
    --output-dir "$out" \
    --count 64 \
    --batch-size 8 \
    --temperature 0.95 \
    --top-k 80 \
    --top-p 0.95 \
    --condition 2_5pct \
    --style "$style" \
    --crop-kind whole_padded \
    --footprint medium \
    --height "$height" \
    --component single \
    --largest-component dominant \
    --bbox-fill target \
    --height-envelope-void target \
    --non-box complex \
    --height-cv "$height_cv" \
    --overhang "$overhang" \
    --facade-hole clean \
    --min-fill 0.005 \
    --max-fill 0.085 \
    --candidate-pool 224 \
    --sort-by-quality \
    --rank-mode creative \
    --max-attempts 384 \
    --air-logit-bias 0.0 \
    --seed "$seed"
}

detail_decode() {
  local style="$1"
  local height="$2"
  local height_cv="$3"
  local overhang="$4"
  local seed="$5"
  local out="$PIPE_OUT/$style"
  mkdir -p "$out"
  "$PY" -m mc_preprocess.apply_latent_masked_detail_refiner \
    --coarse-samples "$COARSE_OUT/$style/samples.npz" \
    --coarse-summary "$COARSE_OUT/$style/summary.json" \
    --export-dir "$FINE_EXPORT" \
    --refiner-checkpoint "$DETAIL_CKPT" \
    --vqvae-checkpoint "$FINE_VQ" \
    --output-dir "$out" \
    --condition 2_5pct \
    --style "$style" \
    --crop-kind whole_padded \
    --footprint medium \
    --height "$height" \
    --component single \
    --largest-component dominant \
    --bbox-fill target \
    --height-envelope-void target \
    --non-box complex \
    --height-cv "$height_cv" \
    --overhang "$overhang" \
    --facade-hole clean \
    --air-logit-bias 2.5 \
    --batch-size 8 \
    --steps 8 \
    --fill-fraction 0.35 \
    --temperature 0.9 \
    --top-k 48 \
    --top-p 0.92 \
    --sample \
    --seed "$seed"
}

select_style() {
  local style="$1"
  local non_box_target="$2"
  local fill_target="$3"
  local seed="$4"
  local out="$SELECT_OUT/$style"
  mkdir -p "$out"
  "$PY" -m mc_preprocess.select_decode_samples \
    --candidate "$style/$style=$PIPE_OUT/$style" \
    --combo-size 1 \
    --total-count 12 \
    --count-range "$style=12:12" \
    --target accidental_hole_score=0.002 \
    --target facade_hole_ratio=0.001 \
    --target largest_component_ratio=1.0 \
    --target non_box_score="$non_box_target" \
    --target fill_ratio="$fill_target" \
    --weights accidental_hole_score=5,facade_hole_ratio=4,largest_component_ratio=3,non_box_score=2,broken_surface_score=3,fill_ratio=2.5,surface_ratio=1.5,interior_ratio=1,bbox_fill_ratio=0.6,height_envelope_void_ratio=0.5,component_count=0.4 \
    --sample-constraint largest_component_ratio='>=0.995' \
    --sample-constraint accidental_hole_score='<=0.025' \
    --sample-penalty-constraint accidental_hole_score='<=0.006' \
    --sample-penalty-constraint facade_hole_ratio='<=0.004' \
    --sample-penalty-weight 2 \
    --output-dir "$out" \
    --variant selected \
    --post-keep-components 2 \
    --post-min-component-ratio 0.002 \
    --post-fill-voids 32 \
    --top-k 12 \
    --random-starts 96 \
    --max-passes 256 \
    --preview-count 12 \
    --panel 260 \
    --thumb-width 420 \
    --seed "$seed"
}

render_selected() {
  local style="$1"
  local selected="$SELECT_OUT/$style/selected"
  "$PY" -m mc_preprocess.render_structure_color_gallery \
    "$selected/samples.npz" \
    --summary "$selected/summary.json" \
    --output-dir "$selected/color_gallery" \
    --count 12 \
    --panel 620 \
    --thumb-width 640 \
    --seed 9300
}

evaluate_all() {
  mkdir -p "$COMPARE_OUT"
  "$PY" -m mc_preprocess.evaluate_structure_quality \
    --set old_style_house="$DATA_ROOT/generated_latent_masked_hier_8to16_10k_bias25_20260531/house" \
    --set old_style_tower="$DATA_ROOT/generated_latent_masked_hier_8to16_10k_bias25_20260531/tower" \
    --set old_style_bridge="$DATA_ROOT/generated_latent_masked_hier_8to16_10k_bias25_20260531/bridge" \
    --set prev8k_house="$DATA_ROOT/generated_pipeline_style_metrics_selected_20260531/house/selected" \
    --set prev8k_tower="$DATA_ROOT/generated_pipeline_style_metrics_selected_20260531/tower/selected" \
    --set prev8k_bridge="$DATA_ROOT/generated_pipeline_style_metrics_selected_20260531/bridge/selected" \
    --set new20k_house="$SELECT_OUT/house/selected" \
    --set new20k_tower="$SELECT_OUT/tower/selected" \
    --set new20k_bridge="$SELECT_OUT/bridge/selected" \
    --output-dir "$COMPARE_OUT" \
    --render-count 0 \
    --panel 520 \
    --seed 9400
}

main() {
  cd "$PROJECT"
  wait_for_training

  sample_coarse house tall varied some 9101
  sample_coarse tower tower strong some 9102
  sample_coarse bridge tall strong strong 9103

  detail_decode house tall varied some 9201
  detail_decode tower tower strong some 9202
  detail_decode bridge tall strong strong 9203

  select_style house 0.42 0.035 9301
  select_style tower 0.38 0.032 9302
  select_style bridge 0.47 0.030 9303

  render_selected house
  render_selected tower
  render_selected bridge
  evaluate_all
}

main "$@"
