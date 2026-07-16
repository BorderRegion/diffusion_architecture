# Dataset Requirements 2026-05-29

This document defines the dataset target for the next Minecraft structure-generation stage.

## Purpose

The current model can generate binary 64^3 structure occupancy, but quality is limited by dataset scale and diversity.

The next dataset expansion should prioritize high-quality building-like structures, preserve material information, and produce enough examples to support more complex models later.

## Quantity Targets

Current dataset:

```text
patches: 8546
patch size: 64^3
format: factorized occupancy/material patch shards
```

Recommended targets:

```text
minimum useful next target:
  30k-50k high-quality 64^3 patches

strong target for complex models:
  100k+ high-quality 64^3 patches
```

Interpretation:

- `8k-10k` patches are enough for route validation and small transformer priors.
- `30k-50k` patches are a practical target for a stronger structure prior.
- `100k+` patches are a safer target for diffusion+transformer, joint structure/material generation, or large conditional models.

Do not reach these numbers by simple duplication. Augmentation is useful, but the dataset should still come from many distinct source structures.

## Source Data Requirements

Acceptable raw sources:

- Minecraft `.schematic`
- Sponge `.schem`
- canonical sparse `.npz` samples already produced by this repo
- other voxel formats only after conversion into the canonical sample format

Canonical sample format:

```text
shape       int32[3]    width, height, length
coords      int32[N,3]  x, y, z coordinates for non-air blocks
block_ids   int32[N]    index into per-sample palette
palette     str[M]      block states or legacy block identifiers
```

The dataset must preserve block identity. Even if the current model trains occupancy only, future material generation needs the original palette/block IDs.

## Factorized Training Dataset Format

The current 64^3 training code expects a factorized export with:

```text
DATASET_ROOT/
  reports/
    summary.json
  shards/
    train/
      train_00000.npz
      ...
    val/
      val_00000.npz
    test/
      test_00000.npz
```

Current reference dataset:

```text
/root/autodl-tmp/mc_build_data/v100/patch64_hq_nowarn_aug10k_v1_occmat512
```

The factorized export should include:

- 64^3 dense or compact patch representations needed by the training loaders.
- downsampled occupancy factors used by factorized priors/refiners.
- material vocabulary metadata.
- structure metric annotations if available.
- split metadata.
- a `reports/summary.json` with patch count, splits, material vocabulary size, downsample factors, and filtering arguments.

The current summary shape should remain compatible with:

```text
mc_preprocess/train_factorized_layout_masked_token_prior.py
mc_preprocess/sample_factorized_layout_masked_token_pipeline.py
mc_preprocess/select_decode_samples.py
```

## Required Patch Properties

Patch size:

```text
64 x 64 x 64
```

Preferred patch type:

```text
whole_padded and building-centered crops
```

Patch should usually contain one meaningful structure or one coherent substructure. Avoid random terrain fragments or arbitrary slices where the building semantics are lost.

Recommended occupancy range:

```text
general:
  fill_ratio roughly 0.01-0.12

low-fill target group:
  0.02-0.05

medium-fill target group:
  0.05-0.10
```

Very sparse patches are often fragments. Very dense patches are often solid boxes or terrain chunks.

## Quality Requirements

High-quality examples should include one or more of:

- roof shapes
- walls
- windows
- doors or entry gaps
- towers
- courtyards
- arches
- bridges or walkways
- interior voids
- multi-height massing
- meaningful connected components, such as a main body plus towers or attached details

Reject or downweight examples with:

- mostly terrain
- random noise or block scatter
- tiny fragments
- pure solid cuboids with no architectural detail
- excessive liquids
- broken imports
- empty or near-empty samples
- extreme single-line/single-plane artifacts
- huge structures cropped into unrecognizable slabs
- repeated duplicates from the same source
- non-building decorative pixel art unless intentionally used as a separate class

For the current project, building-like data is more valuable than generic Minecraft data.

## Structural Metric Targets

The current selection/evaluation code uses:

```text
fill_ratio
surface_ratio
interior_ratio
bbox_fill_ratio
height_envelope_void_ratio
component_count
largest_component_ratio
```

Useful target behavior:

```text
fill_ratio:
  enough mass to define a structure, not too dense

surface_ratio:
  high enough to show detailed exterior geometry

interior_ratio:
  nonzero but not dominated by solid mass

bbox_fill_ratio:
  avoid both tiny fragments and fully packed boxes

height_envelope_void_ratio:
  should be high enough to imply voids, roofs, courtyards, or non-solid height profiles

component_count:
  not necessarily huge, but should allow architectural detail

largest_component_ratio:
  should often be below 1.0; a value near 1.0 for almost every sample means the data/model is dominated by one solid connected body
```

For future dataset filtering, avoid selecting only examples with `largest_component_ratio` near 1.0 and low `height_envelope_void_ratio`; that bias appears in current generated samples.

## Diversity Requirements

The dataset should include diversity across:

- scale
- footprint shape
- height profile
- roof type
- open vs enclosed structures
- towers vs low buildings
- simple houses vs complex complexes
- materials
- architectural styles
- source authors/worlds

Avoid overrepresenting one source or one style. A large dataset made from thousands of near-duplicate crops will not solve the current generalization problem.

## Material Requirements

Even though the current best generation route outputs binary occupancy, future stages should require material preservation.

Keep:

- original block states
- palette entries
- material vocab mappings
- air/non-air separation
- surface/non-surface distinction when exported

Useful material groups:

- stone/cobblestone/brick
- wood/log/planks
- glass
- roof-like blocks
- decorative blocks
- leaves/vines only when part of real structures
- lighting or redstone only when structurally meaningful

Do not collapse all non-air blocks too early in the preprocessing pipeline. Occupancy-only exports are acceptable as derived training views, not as the only archived dataset.

## Splits

Use stable source-level splitting when possible.

Requirement:

```text
Train/val/test should not contain near-duplicate patches from the same original structure.
```

Recommended split:

```text
train: 90-95%
val:   2.5-5%
test:  2.5-5%
```

For very large datasets, a few thousand validation/test examples are enough; do not waste too much curated data in val/test.

## Deduplication

Deduplicate at multiple levels:

1. Exact source file hash.
2. Canonical occupancy hash.
3. Approximate shape similarity.
4. Same source structure cropped many times.

Rules:

- Do not allow large numbers of almost identical crops from one building.
- Keep a small number of useful views/crops per large structure.
- Prefer source diversity over crop count.

## Augmentation Rules

Allowed augmentations:

- rotation by 90-degree increments around vertical axis
- mirroring if it does not break semantics
- small crop/pad variations for large structures

Avoid:

- arbitrary rotations that break voxel grid/building orientation
- excessive copies of the same structure
- augmentation that changes train/val/test leakage

Augmented samples should retain a link to the original source ID.

## Quality Audit Outputs

Every dataset build should write audit reports:

```text
reports/summary.json
reports/reject_summary.json
reports/quality_histograms.json
reports/source_breakdown.json
reports/duplicates.json
reports/sample_gallery/
```

At minimum, summary should include:

- accepted count
- rejected count by reason
- split counts
- fill ratio quantiles
- bbox fill quantiles
- hvoid quantiles
- component count quantiles
- largest component ratio quantiles
- material vocabulary stats
- source counts

The sample gallery should include random examples and metric-extreme examples, not only best-looking examples.

## Visual QA

Before training on a new dataset, generate galleries for:

- random accepted samples
- low-fill samples
- medium-fill samples
- high-fill samples
- high hvoid samples
- low hvoid samples
- high component-count samples
- likely duplicate clusters
- rejected examples by reason

The dataset should be visually inspected. Metrics are not enough.

## Suggested Acceptance Filters

Initial conservative filters can be:

```text
non_air > minimum threshold
fill_ratio between roughly 0.01 and 0.12
bbox_fill_ratio not too close to 0 or 1
largest_component_ratio not always near 1.0
height_envelope_void_ratio above a minimum for complex-building subsets
reject mostly-liquid samples
reject samples dominated by leaves/terrain unless intentionally selected
reject broken or invalid palettes
```

Keep filter thresholds configurable. The goal is not to remove every unusual structure; the goal is to prevent the training distribution from being dominated by bad or uninformative examples.

## Dataset Tiers

Recommended tier labels:

```text
tier_a:
  high-confidence building-like structures
  used for primary training

tier_b:
  plausible structures or useful partial buildings
  used for augmentation/secondary experiments

tier_c:
  noisy, terrain-heavy, decorative, or uncertain
  archived but not used by default
```

Primary next training should use `tier_a` plus carefully sampled `tier_b`.

## Rebuild Expectations

After dataset expansion, rebuild:

```text
64^3 factorized patch export
structure metrics annotations
layout template metadata
material vocabulary mappings
train/val/test splits
```

Then rerun:

```text
layout prior training
candidate-pool sampling
multiseed mixed-pool selection
color diagnostic rendering
```

Compare against current best:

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

5_10 multiseed:
  score=0.260474
  fill=0.066111
  surface=0.758486
  interior=0.241514
  hvoid=0.401779
  bbox=0.293907
  comps=4.6250
  largest=0.999504
```

The new dataset is useful only if it improves visual quality and the structural metrics, especially:

```text
height_envelope_void_ratio
largest_component_ratio
component_count
surface/interior balance
```

## Practical Recommendation

Next data expansion should aim for:

```text
30k-50k tier_a/tier_b high-quality 64^3 patches
source-level deduplication
material-preserving canonical samples
visual galleries before training
```

Do not spend GPU time on a much more complex model until the dataset is expanded and audited.
