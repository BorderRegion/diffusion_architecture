# Experiment Handoff 2026-05-29

This document summarizes the current Minecraft structure-generation work so a later session can continue without reconstructing the full history from chat.

## Goal

Generate higher-quality Minecraft building-like 64^3 voxel structures.

The current active target is structure generation first. Material/color generation is not solved yet. The best current generated samples are binary occupancy only: `0=air`, `1=occupied`.

## Current Machines

V100 GPU machine:

```text
ssh -p <PORT> <USER>@<GPU_HOST>
repo: /root/litai
python: /root/miniconda3/bin/python
main data root: /root/autodl-tmp/mc_build_data/v100
```

CPU/data machine:

```text
ssh -p <PORT> <USER>@<CPU_HOST>
main data root: /home/ubuntu/mc_build_data
```

The V100 machine was checked after the latest run. No train/sample/select jobs were left running; only AutoDL Jupyter/TensorBoard services remained.

## Current Dataset

Current factorized 64^3 dataset:

```text
CPU source:
  /home/ubuntu/mc_build_data/factorized/patch64_hq_nowarn_aug10k_v1_occmat512

V100 target:
  /root/autodl-tmp/mc_build_data/v100/patch64_hq_nowarn_aug10k_v1_occmat512
```

Integrity:

```text
summary sha256:
  9920df7c154e27300da118713c6fbbace251211937b29fc41f7560e6118907e0

patches:
  8546

splits:
  train=8416
  val=72
  test=58

shards:
  11
```

The CPU source and V100 target matched on 2026-05-29. No large resync was needed after switching from T4 to V100.

## Important Baseline Before This Round

The older frozen baseline is documented in:

```text
BASELINE_FREEZE_2026-05-27.md
```

That baseline was a 32^3 factorized geometry/material pipeline. It was useful but not enough for the current 64^3 generation target.

## Main Code Paths

Current relevant modules:

```text
mc_preprocess/train_factorized_token_transformer_prior.py
mc_preprocess/train_factorized_layout_masked_token_prior.py
mc_preprocess/sample_factorized_layout_masked_token_pipeline.py
mc_preprocess/select_decode_samples.py
mc_preprocess/mix_generated_samples.py
mc_preprocess/render_structure_color_gallery.py
```

Current reproducible scripts:

```text
run_v100_structure_continuous_prior_20260529.sh
run_v100_structure_continuous_mixed_pool_20260529.sh
run_v100_structure_continuous_multiseed_mixed_pool_20260529.sh
```

The multiseed script was patched to use the faster two-stage process:

1. Generate second-seed random/ranked candidate pools.
2. Merge seed-1 and seed-2 pools into `random_all` and `ranked_all`.
3. Select across two merged pools instead of doing direct four-pool combinatorial selection.

The direct four-pool selector was too slow and should not be used as the default.

## Models Tried

### 1. Discrete `structure_metrics` Prior

This was an early conditioning route using discrete structural metric buckets.

Best validation:

```text
val_nll=0.738855 at step 1200
```

Sampling quality was not good enough:

```text
2_5 generated average:
  fill=0.045714
  surface=0.766431
  interior=0.233569
  hvoid=0.319454
  bbox=0.267697
  comps=9.5
  largest=0.982139

5_10 generated average:
  fill=0.088215
  surface=0.760537
  interior=0.239463
  hvoid=0.349242
  bbox=0.325528
  comps=6.0
  largest=0.992890
```

Conclusion:

```text
Usable as an ablation, but not the best route.
```

### 2. Linear `structure_continuous` Prior

This is the current primary prior route.

Continuous condition values:

```text
fill_ratio
component_count
largest_component_ratio
bbox_fill_ratio
height_envelope_void_ratio
surface_ratio
interior_ratio
```

Checkpoint:

```text
remote:
  /root/autodl-tmp/mc_build_data/v100/patch64_hq_nowarn_f2_layout_edgebit_structure_continuous_prior_v1/checkpoint_best_nll.pt

local:
  remote_artifacts/v100/patch64_hq_nowarn_f2_layout_edgebit_structure_continuous_prior_v1
```

Best validation:

```text
val_nll=0.743005 at step 600
```

Formal selected samples:

```text
remote/local:
  structure_continuous_prior_samples_20260529
```

Results:

```text
2_5:
  quality=1.139823
  fill=0.031054
  surface=0.878632
  interior=0.121368
  hvoid=0.557705
  bbox=0.224788
  comps=4.9375
  largest=0.999064

5_10:
  quality=1.112477
  fill=0.069529
  surface=0.786375
  interior=0.213625
  hvoid=0.440085
  bbox=0.357840
  comps=4.1875
  largest=0.999587
```

Conclusion:

```text
Best prior route so far. It became much stronger once candidate pools and sample-level selection were added.
```

### 3. MLP `structure_continuous` Conditioning

Implemented configurable continuous-condition projection:

```text
--continuous-condition-hidden
--continuous-condition-layers
--continuous-condition-proj-dropout
```

Checkpoint:

```text
remote:
  /root/autodl-tmp/mc_build_data/v100/patch64_hq_nowarn_f2_layout_edgebit_structure_continuous_mlp_prior_v1

local:
  remote_artifacts/v100/patch64_hq_nowarn_f2_layout_edgebit_structure_continuous_mlp_prior_v1
```

Best validation:

```text
val_nll=0.741773 at step 600
```

Results:

```text
2_5:
  quality=1.306914
  fill=0.030314
  surface=0.882792
  interior=0.117208
  hvoid=0.556389
  bbox=0.215923
  comps=4.75
  largest=0.998533

5_10:
  quality=1.189436
  fill=0.069550
  surface=0.785503
  interior=0.214497
  hvoid=0.443764
  bbox=0.368764
  comps=3.5625
  largest=0.999774
```

Conclusion:

```text
Validation NLL was slightly better than the linear route, but actual selected samples were not better.
Keep this as an ablation, not the primary route.
```

### 4. Ranked Layout Template Selection

Added sampling options:

```text
--layout-template-rank-by-target
--layout-template-ranked-pool
```

Purpose:

```text
Rank template rows by closeness to the continuous structural target before sampling.
```

Formal ranked-template results with the linear checkpoint:

```text
remote/local:
  structure_continuous_ranked_template_samples_20260529
```

Results:

```text
2_5 ranked:
  quality=1.201240
  candidate_quality=3.912747
  fill=0.032133
  surface=0.861223
  interior=0.138777
  hvoid=0.523151
  bbox=0.242015
  comps=3.375
  largest=0.999451

5_10 ranked:
  quality=1.309349
  candidate_quality=13.160239
  fill=0.068677
  surface=0.774835
  interior=0.225165
  hvoid=0.406348
  bbox=0.327063
  comps=5.00
  largest=0.999370
```

Conclusion:

```text
Useful as a source of additional candidate diversity.
Not strong enough as the only/default sampling route.
```

### 5. Candidate Pool Saving and Mixed-Pool Selection

Added sampling option:

```text
--save-candidates
--candidate-preview-count
```

When enabled, each sample run writes:

```text
OUTPUT/samples.npz
OUTPUT/summary.json
OUTPUT/candidates/samples.npz
OUTPUT/candidates/summary.json
OUTPUT/candidates/contact_sheet.png
```

Selector:

```text
mc_preprocess/select_decode_samples.py
```

This made the biggest improvement. Instead of trusting one selected set from one sampler run, generate random and ranked candidate pools, then select a no-repeat mixture at sample level.

Formal single-seed pools:

```text
remote:
  /root/autodl-tmp/mc_build_data/v100/structure_continuous_candidate_pools_20260529

local:
  remote_artifacts/v100/structure_continuous_candidate_pools_20260529
```

Single-seed pools:

```text
2_5_random:  96 candidates
2_5_ranked:  96 candidates
5_10_random: 96 candidates
5_10_ranked: 96 candidates
```

Single-seed mixed selection:

```text
remote:
  /root/autodl-tmp/mc_build_data/v100/structure_continuous_mixed_pool_selected_20260529

local:
  remote_artifacts/v100/structure_continuous_mixed_pool_selected_20260529
```

Results:

```text
2_5 mixed:
  score=0.153067
  fill=0.030304
  surface=0.875570
  interior=0.124430
  hvoid=0.526043
  bbox=0.235618
  comps=6.0625
  largest=0.998364
  selection=random 11, ranked 5

5_10 mixed:
  score=0.345068
  fill=0.067944
  surface=0.761209
  interior=0.238791
  hvoid=0.417135
  bbox=0.293323
  comps=4.6875
  largest=0.999415
  selection=random 7, ranked 9
```

Conclusion:

```text
This was the first route that clearly beat the plain linear prior samples.
```

### 6. Multiseed Mixed-Pool Selection

Multiseed workflow:

1. Reuse seed-1 random/ranked pools.
2. Generate seed-2 random/ranked pools.
3. Merge seed-1 and seed-2 into `random_all` and `ranked_all`.
4. Select from the two merged pools.

Artifacts:

```text
remote candidate pools:
  /root/autodl-tmp/mc_build_data/v100/structure_continuous_candidate_pools_20260529

local candidate pools:
  remote_artifacts/v100/structure_continuous_candidate_pools_20260529

remote merged pools:
  /root/autodl-tmp/mc_build_data/v100/structure_continuous_multiseed_merged_pools_20260529

local merged pools:
  remote_artifacts/v100/structure_continuous_multiseed_merged_pools_20260529

remote final selected:
  /root/autodl-tmp/mc_build_data/v100/structure_continuous_multiseed_mixed_selected_20260529

local final selected:
  remote_artifacts/v100/structure_continuous_multiseed_mixed_selected_20260529
```

Results:

```text
2_5 multiseed:
  score=0.066631
  fill=0.030383
  surface=0.875855
  interior=0.124145
  hvoid=0.513669
  bbox=0.236730
  comps=7.8125
  largest=0.998260
  selection=random 11, ranked 5

5_10 multiseed:
  score=0.260474
  fill=0.066111
  surface=0.758486
  interior=0.241514
  hvoid=0.401779
  bbox=0.293907
  comps=4.6250
  largest=0.999504
  selection=random 6, ranked 10
```

Conclusion:

```text
Current best output. It improves both target ranges without retraining the prior.
```

## Current Best Pipeline

Use:

```text
linear structure_continuous prior
+ random/ranked candidate pools
+ save full candidates
+ two-stage multiseed mixed-pool selection
```

Do not promote MLP continuous conditioning yet.

Do not default to direct four-pool selection; use merged two-pool selection.

## Current Visual Inspection

The generated outputs are binary occupancy. They do not contain real block/material IDs.

New diagnostic renderer:

```text
mc_preprocess/render_structure_color_gallery.py
```

Generated clearer color previews:

```text
2_5:
  remote_artifacts/v100/structure_continuous_multiseed_mixed_selected_20260529/2_5_multiseed_fast/color_render/color_contact_sheet.png
  remote_artifacts/v100/structure_continuous_multiseed_mixed_selected_20260529/2_5_multiseed_fast/color_render/iso_only_contact_sheet.png

5_10:
  remote_artifacts/v100/structure_continuous_multiseed_mixed_selected_20260529/5_10_multiseed_fast/color_render/color_contact_sheet.png
  remote_artifacts/v100/structure_continuous_multiseed_mixed_selected_20260529/5_10_multiseed_fast/color_render/iso_only_contact_sheet.png
```

The colors are diagnostic, not real Minecraft materials:

```text
blue=low
green=middle
gold=high
shading=exposed surface/light direction
```

Visual assessment:

- 2_5 has some plausible shell, tower, roofline, and partial-building forms.
- 5_10 includes some courtyard/open-center forms.
- Many samples are still too blocky or too much like a single solid mass.
- This matches metrics: `largest_component_ratio` remains too high, and `height_envelope_void_ratio` is still too low for richer structures.

## Current Problems

### Dataset scale is still too small

The current 8546 patches are enough for route validation, not enough for robust complex generation.

Practical target:

```text
short term: 30k-50k high-quality patches
long term: 100k+ high-quality patches
```

For diffusion+transformer, material generation, or more ambitious model families, 100k+ high-quality examples is the safer target.

### Current output has no material generation

Final selected samples are:

```text
shape: (16, 64, 64, 64)
dtype: int16
values: [0, 1]
```

So current samples cannot be rendered with true block colors.

To generate real colorful Minecraft structures later, either:

1. Train a material model conditioned on generated occupancy.
2. Train a joint structure+material model.
3. Use a two-stage route: structure first, then material infill/refinement.

### 5_10 still has weak void/interior structure

5_10 best multiseed:

```text
hvoid=0.401779
largest=0.999504
```

The model is still biased toward one dominant component. It can make holes and courtyards, but too inconsistently.

### Validation NLL is not enough

The MLP prior had better validation NLL than the linear prior but worse selected samples. Continue using visual/metric selection, not NLL alone.

## What To Do Next

Recommended next work order:

1. Expand the dataset with strict quality filters.
2. Keep the current best pipeline as the evaluation harness.
3. Generate larger candidate pools from the current model to test whether selection still improves.
4. Tune 5_10 selection pressure for `height_envelope_void_ratio` and `largest_component_ratio`.
5. Only retrain larger/complex models after the dataset is meaningfully expanded.

Concrete next experiments:

```text
Candidate diversity:
  generate more seeds and merge into random_all/ranked_all
  try candidate_count=192 or 384 per pool if GPU time permits

5_10 targeted selection:
  increase hvoid weight
  add soft penalty for largest_component_ratio near 1.0
  add sample-level penalty constraints for overly solid boxes

Data:
  grow to 30k-50k high-quality patches first
  preserve material IDs even if the immediate model trains occupancy only
```

## Validation Commands

Local checks that passed:

```bash
bash -n ./run_v100_structure_continuous_multiseed_mixed_pool_20260529.sh
python -m py_compile \
  mc_preprocess/sample_factorized_layout_masked_token_pipeline.py \
  mc_preprocess/mix_generated_samples.py \
  mc_preprocess/select_decode_samples.py \
  mc_preprocess/train_factorized_layout_masked_token_prior.py \
  mc_preprocess/train_factorized_token_transformer_prior.py \
  mc_preprocess/render_structure_color_gallery.py
```

The same script/module checks also passed on the V100 repo after uploading the latest code.
