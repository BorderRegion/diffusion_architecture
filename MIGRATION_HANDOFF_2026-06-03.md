# Minecraft Building Generation Migration Handoff

Date: 2026-06-03

This file is the migration entry point. Use it before reading the older long status logs.

## Stop State

- Do not continue training on the old host. The server was shut down and its SSH endpoint became unreachable.
- The current work should be migrated to a new host.
- The main route is no longer the old 3D UNet/refiner route.
- Current main route:

```text
80k procedural Minecraft role scaffold data
-> 8^3 architectural role-token MaskGIT coarse prior
-> 8^3 -> 16^3 coarse-conditioned masked role-token refiner
-> constrained / anchor-clean / selector-sweep sampling
-> 64^3 deterministic scaffold/material expansion and diagnostic rendering
```

## Current Best Results

### Balanced Best: V1.1 Anchor-Clean

Local artifact:

```text
remote_artifacts/v100/role_token_hier_pipeline_8to16_fast_v1_anchorclean_global_selected_20260602
```

Metrics:

```text
safe candidates: 365 / 576
fill: 0.08039
LCR: 0.97722
components: 4.50
accidental hole: 0.000158
facade hole: 0.000086
broken surface: 0.000044
non-box: 0.45356
tower: 0.60642
role entropy: 1.59134
```

Read:

- Still the best balanced checkpoint if tower/readability is weighted heavily.
- Not final quality; buildings remain somewhat blocky/fragment-prone.

### Safety/Complexity Gate Best: V1.3 Selector Sweep Strict

Remote artifact was started before shutdown:

```text
/root/autodl-tmp/mc_build_data/v100/role_token_hier_pipeline_8to16_coarsepool_v13_sweep_best_selected_20260603
```

The render/fetch is pending because old SSH became unreachable.

Sweep metrics found:

```text
components: 3.77
LCR: 0.97488
non-box: 0.46054
accidental hole: 0.000069
facade hole: 0.000000
broken surface: 0.000018
tower: 0.51710
role entropy: 1.56488
```

Read:

- This is the first selected set satisfying the gate:
  - component count below 4.5
  - non-box above 0.45
  - holes essentially zero
- It is not an unambiguous visual win over V1.1 because tower score and role entropy are lower.
- Render it on the new host or fetch it from the old disk if possible.

## What Has Been Tried

### Old UNet / Refiner Route

Status:

- Abandoned as mainline.
- Keep only as a baseline/safety finalizer.

Reason:

- v3 strict10k only made a tiny improvement:
  - non-box 0.32026 -> 0.32153
  - tower 0.60776 -> 0.61494
- It remained visually boring and close to box-like masses.

### Role-Token V1

Result:

- Proved the new route can generate much richer non-box structures.
- Raw constrained selected non-box reached about 0.529.
- Failure: component count about 12.65, LCR about 0.962.

Conclusion:

- Worth continuing.
- Main problem is attached complexity: interesting parts are not reliably connected to the main structure.

### V1.1 Anchor-Clean

Result:

- Token-level anchor cleanup is better than blunt 64^3 component cleanup.
- Component count 12.65 -> 4.50 while keeping non-box above 0.45.

Conclusion:

- Best balanced baseline.

### Anchor-Loss V1.2

Result:

- Anchor-loss fine-tune did not beat fast-v1.
- Validation token NLL got slightly worse.
- `target_outside_anchor_occ_ratio` was 0.0, so the outside-anchor loss signal was weak.

Conclusion:

- Do not continue anchor-loss-only training.

### Hard Coarse-Pool V1.2

Result:

- Very safe, holes reached 0 in selected anchor-clean set.
- Over-regularized geometry.
- non-box dropped to about 0.429, tower to about 0.450.

Conclusion:

- Useful negative result and safety fallback, not the main route.

### Soft Coarse-Pool V1.3

Result:

- Raw: non-box 0.531 but components 9.21.
- Anchor-clean: non-box 0.473, components 4.69, LCR 0.974, holes very low.

Conclusion:

- Progress, but not a clear overall win over V1.1.
- Selector sweep found better low-component tradeoffs.

## Must Preserve / Copy To New Host

Use these remote paths if old disk or old host storage can be accessed. The local handoff package contains code and summaries, but not all full datasets/checkpoints.

### Minimum For Latest Role-Token Route

```text
/root/litai
/root/autodl-tmp/mc_build_data/v100/procedural_minecraft_creative_80k_v2_role_scaffold_full_20260601
/root/autodl-tmp/mc_build_data/v100/procedural_minecraft_creative_80k_v2_role_tokens8_20260602
/root/autodl-tmp/mc_build_data/v100/procedural_minecraft_creative_80k_v2_role_tokens16_20260602
/root/autodl-tmp/mc_build_data/v100/role_token_masked_transformer_coarse8_fast_v1_20260602
/root/autodl-tmp/mc_build_data/v100/role_token_hier_refiner_8to16_fast_v1_20260602
/root/autodl-tmp/mc_build_data/v100/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_f2f4f8_20260530_occmat512/material_vocab_512.json
```

### Useful Generated Candidate Pools

```text
/root/autodl-tmp/mc_build_data/v100/role_token_hier_pipeline_8to16_fast_v1_constrained_v2_samples_20260602
/root/autodl-tmp/mc_build_data/v100/role_token_hier_pipeline_8to16_fast_v1_constrained_v2_anchorclean_samples_20260602
/root/autodl-tmp/mc_build_data/v100/role_token_hier_pipeline_8to16_fast_v1_anchorclean_global_selected_20260602
/root/autodl-tmp/mc_build_data/v100/role_token_hier_pipeline_8to16_anchorloss_v1_compare_20260602
/root/autodl-tmp/mc_build_data/v100/role_token_hier_pipeline_8to16_coarsepool_v12_20260602
/root/autodl-tmp/mc_build_data/v100/role_token_hier_pipeline_8to16_coarsepool_v13_soft_20260603
/root/autodl-tmp/mc_build_data/v100/role_token_hier_pipeline_8to16_coarsepool_v13_selector_sweep_20260603
/root/autodl-tmp/mc_build_data/v100/role_token_hier_pipeline_8to16_coarsepool_v13_sweep_best_selected_20260603
```

If the old generated pools are unavailable, they can be regenerated from the model checkpoints and scripts, but that costs time.

## Key Scripts

Latest route scripts:

```text
run_role_anchorloss_compare_20260602.sh
run_role_coarsepool_v12_20260602.sh
run_role_coarsepool_v13_soft_20260603.sh
run_role_v13_selector_sweep_20260603.sh
run_role_v13_sweep_best_select_20260603.sh
```

Key Python modules:

```text
mc_preprocess/export_role_token_dataset.py
mc_preprocess/train_role_token_masked_transformer.py
mc_preprocess/sample_role_token_masked_transformer.py
mc_preprocess/train_role_token_hier_refiner.py
mc_preprocess/sample_role_token_hier_pipeline.py
mc_preprocess/postprocess_role_token_anchors.py
mc_preprocess/select_creative_global_samples.py
mc_preprocess/sweep_creative_selector.py
mc_preprocess/render_presentation_gallery.py
mc_preprocess/evaluate_structure_quality.py
```

## New Host Setup

Recommended base:

```bash
mkdir -p /root/litai
mkdir -p /root/autodl-tmp/mc_build_data/v100
```

Copy repo:

```bash
rsync -a --info=progress2 ./ /root/litai/
cd /root/litai
export PYTHONPATH=/root/litai
```

Install expected Python dependencies:

```bash
pip install numpy pillow torch tqdm
```

Then run compile checks:

```bash
python -m py_compile \
  mc_preprocess/train_role_token_masked_transformer.py \
  mc_preprocess/sample_role_token_masked_transformer.py \
  mc_preprocess/train_role_token_hier_refiner.py \
  mc_preprocess/sample_role_token_hier_pipeline.py \
  mc_preprocess/postprocess_role_token_anchors.py \
  mc_preprocess/select_creative_global_samples.py \
  mc_preprocess/sweep_creative_selector.py
```

## First Things To Do After Migration

1. Verify copied data/checkpoints:

```bash
ls -lh /root/autodl-tmp/mc_build_data/v100/role_token_masked_transformer_coarse8_fast_v1_20260602/checkpoint_best_nll.pt
ls -lh /root/autodl-tmp/mc_build_data/v100/role_token_hier_refiner_8to16_fast_v1_20260602/checkpoint_best_nll.pt
ls -lh /root/autodl-tmp/mc_build_data/v100/procedural_minecraft_creative_80k_v2_role_tokens8_20260602/summary.json
ls -lh /root/autodl-tmp/mc_build_data/v100/procedural_minecraft_creative_80k_v2_role_tokens16_20260602/summary.json
```

2. Finish or rerun V1.3 sweep-best selected render:

```bash
cd /root/litai
export PYTHONPATH=/root/litai
./run_role_v13_sweep_best_select_20260603.sh
```

3. Pull/inspect:

```text
/root/autodl-tmp/mc_build_data/v100/role_token_hier_pipeline_8to16_coarsepool_v13_sweep_best_selected_20260603/contact_sheet.png
/root/autodl-tmp/mc_build_data/v100/role_token_hier_pipeline_8to16_coarsepool_v13_sweep_best_selected_20260603/summary.json
```

4. Compare visually against:

```text
remote_artifacts/v100/role_token_hier_pipeline_8to16_fast_v1_anchorclean_global_selected_20260602/contact_sheet.png
remote_artifacts/v100/role_token_hier_pipeline_8to16_coarsepool_v13_soft_20260603/fine_all_pool6_target3_anchorclean_global_selected/contact_sheet.png
```

## Next Real Technical Direction

If V1.3 sweep-best looks acceptable:

- Keep it as the current safety/complexity checkpoint.
- Still continue toward better connectivity.

If it still looks broken/boring:

- Do not return to UNet/refiner-only training.
- Do not keep tuning hard/soft support dilation only.
- Implement connectivity-aware MaskGIT sampling:
  - during iterative unmasking, prioritize occupied token generation near the current main component / coarse support,
  - delay or penalize unsupported occupied islands,
  - allow complexity to grow from the scaffold outward instead of appearing as detached fragments.

If sampler guidance is insufficient:

- Train the 8->16 refiner with synthetic bridge/contact objectives.
- Avoid anchor-loss-only objective, because current data has no useful outside-anchor occupied target signal.

## Local Package Contents

The migration package should include:

```text
MIGRATION_HANDOFF_2026-06-03.md
CURRENT_OPTIMIZATION_STATUS_2026-05-31.md
NEXT_GOAL_CORE_OBJECTIVES_2026-05-31.md
mc_preprocess/
run_role_*.sh
remote_artifacts/
remote_artifacts/wallpapers/
```

The local `remote_artifacts` folder contains summaries, contact sheets, logs, and some checkpoints from earlier work. It is not guaranteed to contain every large dataset or latest role-token checkpoint.
