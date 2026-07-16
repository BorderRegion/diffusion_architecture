# Baseline Freeze 2026-05-27

This file freezes the current best 32^3 factorized Minecraft building pipeline before the next dataset expansion stage.

## Current Best Pipeline

Data:

```text
/root/autodl-tmp/mc_build_data/factorized/patch32_aug_whole_hq_v1_occmat512
```

Coarse f4 prior:

```text
/root/autodl-tmp/mc_build_data/t4/factorized_coarse_f4_prior_v1/checkpoint_best_iou.pt
```

Geometry refiner:

```text
/root/autodl-tmp/mc_build_data/t4/factorized_cellpattern32_f4_to_f1_pos3_dice1_v1/checkpoint_best_iou.pt
```

Material model:

```text
/root/autodl-tmp/mc_build_data/t4/factorized_material32_refinerocc_cellpos3_intersection_v1/checkpoint_best_accuracy.pt
```

Recommended geometry decoding:

```text
--input-factor 4 --decode-mode threshold --threshold-f1 0.50 --restrict-to-budget
```

For test split, threshold `0.55` had the best geometry IoU in the small sweep, but `0.50` is the default baseline because it matched the chosen validation setting and keeps more recall.

## Metrics

Old f4 direct geometry baseline:

- Val IoU: `0.3625142350564269`
- Test IoU: `0.3671886278524905`

Current cell-pattern geometry:

- Val IoU at threshold `0.50`: `0.3760096161695891`
- Test IoU at threshold `0.50`: `0.3779732803369156`
- Test IoU at threshold `0.55`: `0.3785529736394667`

Material, same geometry at threshold `0.50`:

- Old GT-occupancy material val `material_acc_intersection`: `0.06927223315159535`
- Refiner-occupancy material val `material_acc_intersection`: `0.07792505172316991`
- Old GT-occupancy material test `material_acc_intersection`: `0.044702293856881466`
- Refiner-occupancy material test `material_acc_intersection`: `0.055281106760123586`

## Local Synced Outputs

```text
remote_artifacts/t4/best_cell_pos3_val_t0.50
remote_artifacts/t4/best_cell_pos3_test_t0.55
remote_artifacts/t4/factorized_pipeline_samples_f4_cellpattern_pos3_restrict_t050_v1
remote_artifacts/t4/refinerocc_val
remote_artifacts/t4/refinerocc_test
remote_artifacts/t4/oldmat_val
remote_artifacts/t4/oldmat_test
```

## Reproduce Evaluation

```bash
PROJECT=/root/autodl-tmp/mc_preprocess_project
DATA=/root/autodl-tmp/mc_build_data/factorized/patch32_aug_whole_hq_v1_occmat512
GEOM=/root/autodl-tmp/mc_build_data/t4/factorized_cellpattern32_f4_to_f1_pos3_dice1_v1/checkpoint_best_iou.pt
MAT=/root/autodl-tmp/mc_build_data/t4/factorized_material32_refinerocc_cellpos3_intersection_v1/checkpoint_best_accuracy.pt
OUT=/root/autodl-tmp/mc_build_data/t4/factorized_pipeline_baseline_freeze_eval

PYTHONPATH=$PROJECT /root/miniconda3/bin/python -m mc_preprocess.evaluate_factorized_pipeline "$DATA" \
  --output-dir "$OUT" \
  --input-factor 4 \
  --direct-refiner "$GEOM" \
  --material-checkpoint "$MAT" \
  --split val \
  --preview-count 8 \
  --decode-mode threshold \
  --threshold-f1 0.50 \
  --restrict-to-budget
```

## Reproduce Sampling

```bash
PROJECT=/root/autodl-tmp/mc_preprocess_project
DATA=/root/autodl-tmp/mc_build_data/factorized/patch32_aug_whole_hq_v1_occmat512
PRIOR=/root/autodl-tmp/mc_build_data/t4/factorized_coarse_f4_prior_v1/checkpoint_best_iou.pt
GEOM=/root/autodl-tmp/mc_build_data/t4/factorized_cellpattern32_f4_to_f1_pos3_dice1_v1/checkpoint_best_iou.pt
MAT=/root/autodl-tmp/mc_build_data/t4/factorized_material32_refinerocc_cellpos3_intersection_v1/checkpoint_best_accuracy.pt
OUT=/root/autodl-tmp/mc_build_data/t4/factorized_pipeline_samples_f4_cellpattern_pos3_refinerocc_t050_v1

PYTHONPATH=$PROJECT /root/miniconda3/bin/python -m mc_preprocess.sample_factorized_pipeline "$DATA" \
  --output-dir "$OUT" \
  --coarse-checkpoint "$PRIOR" \
  --direct-refiner "$GEOM" \
  --material-checkpoint "$MAT" \
  --count 16 \
  --seed 4242 \
  --threshold-f1 0.50 \
  --restrict-to-budget
```

## Decision

The current model line is good enough to freeze as the baseline. The next major work should be dataset expansion and cleaning, not more small T4 model tweaks.

Immediate next dataset target:

- Expand clean 32^3 whole-building factorized data from `1190` samples to at least `5000+`.
- Prefer `10000+` if strict audit quality holds.
- Do not merge raw downloaded candidates until they parse, preview correctly, and pass whole-building audit.

T4 server can be shut down after syncing any checkpoint/output that must be preserved locally or to the CPU host. Dataset processing can continue on the CPU SSH host.
