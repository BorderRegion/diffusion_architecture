# CityJSON Building Data Route 2026-05-29

## Decision

Use CityJSON/CityGML-style civic building datasets as structure-pretraining
data, starting with 3DBAG.

This route is not a replacement for native Minecraft block-state data. It is a
way to get many clean, building-like 64^3 occupancy samples:

```text
city/building occupancy pretrain -> native Minecraft block-semantics fine-tune
```

## Current 3DBAG Pilot Evidence

Remote outputs:

```text
/home/ubuntu/mc_build_data/preprocessed/3dbag_cityjson_pilot_20260529_v1
/home/ubuntu/mc_build_data/exports/patch64_3dbag_cityjson_pilot_20260529_geomfilter_v1
/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529/3dbag_cityjson_pilot_20260529_summary.json
```

Pilot result:

```text
fetched features: 272
accepted canonical CityJSON samples: 242
geometry-filtered patch64 samples: 236
duplicate occupancy hashes: 0
duplicate block hashes: 0
validate_patches status: passed
palette size: 2
labels: building + cityjson_voxelized + occupancy_only
```

Visual inspection of pulled contact sheets:

```text
remote_artifacts/dataset_hunt_20260529_latest/3dbag_cityjson_pilot_20260529/source_contact_sheet.png
remote_artifacts/dataset_hunt_20260529_latest/3dbag_cityjson_pilot_20260529/patch_contact_sheet.png
```

Quality judgment:

- Mostly real building shells, roof massing, height variation, and footprints.
- No visible redstone, trees, vehicles, terrain chunks, pixel art, or front-view
  schematic drawings in the checked gallery.
- Many samples are simple residential/urban shells, so they add structural
  priors but not decorative Minecraft block grammar.

## Implemented Files

```text
mc_preprocess/import_cityjson_buildings.py
fetch_3dbag_cityjson_20260529.py
run_3dbag_cityjson_pilot_20260529.sh
run_3dbag_cityjson_scale_20260529.sh
run_3dbag_cityjson_batch_20260529.sh
run_3dbag_cityjson_merge_20260529.sh
```

The importer maps CityJSON coordinates to Minecraft canonical axes as:

```text
city x -> minecraft x
city z -> minecraft y
city y -> minecraft z
```

## Completed Scale Run 1

Remote outputs:

```text
/home/ubuntu/mc_build_data/preprocessed/3dbag_cityjson_scale_20260529_v1
/home/ubuntu/mc_build_data/exports/patch64_3dbag_cityjson_scale_20260529_geomfilter_v1
/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529/3dbag_cityjson_scale_20260529_summary.json
```

Result:

```text
fetched features: 6,706
accepted canonical CityJSON samples: 5,000
raw patch64 samples after source dedupe: 4,998
geometry-filtered patch64 samples: 4,978
duplicate occupancy hashes in filtered export: 0
duplicate block hashes in filtered export: 0
validate_patches status: passed
palette size: 2
labels: building + cityjson_voxelized + occupancy_only
```

Visual inspection of pulled contact sheets:

```text
remote_artifacts/dataset_hunt_20260529_latest/3dbag_cityjson_scale_20260529/source_contact_sheet.png
remote_artifacts/dataset_hunt_20260529_latest/3dbag_cityjson_scale_20260529/patch_contact_sheet.png
```

Quality judgment:

- Mostly real building shells, roof forms, footprints, and massing.
- Much cleaner than native Kaggle/Text2MC-style sources for structural learning.
- Still occupancy-only and often simple urban/residential shells.
- A small number of sparse/planar cases remain, so later batches should keep
  the geometry filter and cross-batch dedupe enabled.

## Batch Expansion

Use `run_3dbag_cityjson_batch_20260529.sh` for future batches. It preserves the
same importer/export/filter/preview path while parameterizing:

```text
BATCH_NAME
GRID_X0 / GRID_Y0 / GRID_STEP / GRID_NX / GRID_NY
MAX_TOTAL_FEATURES
TARGET_ACCEPTED
FETCH_SLEEP
```

Each batch writes to isolated `external`, `preprocessed`, `exports`, preview,
and summary paths derived from `BATCH_NAME`.

After two or more batches finish, use `run_3dbag_cityjson_merge_20260529.sh`
on their preprocessed directories. It merges canonical samples with global
`occupancy_hash` dedupe, validates the merged canonical set, exports 64^3
patches, applies the same geometry filter, renders previews, and writes a
merged summary.

Active expansion batch:

```text
BATCH_NAME=3dbag_cityjson_rotterdam_20260529
GRID_X0=88000
GRID_Y0=434000
GRID_NX=6
GRID_NY=6
GRID_STEP=1000
MAX_TOTAL_FEATURES=8500
TARGET_ACCEPTED=6000
FETCH_SLEEP=1.1
```

Started at about 2026-05-29 23:29 CST and completed at about 2026-05-30 01:12
CST.

Result:

```text
fetched features: 9,182
accepted canonical CityJSON samples: 6,000
raw patch64 samples: 6,000
geometry-filtered patch64 samples: 5,955
duplicate occupancy hashes in filtered export: 0
duplicate block hashes in filtered export: 0
validate_patches status: passed
palette size: 2
labels: building + cityjson_voxelized + occupancy_only
```

Cross-export summary with scale run 1:

```text
combined filtered patches: 10,933
unique occupancy hashes: 10,933
unique block hashes: 10,933
cross-export duplicate occupancy hashes: 0
cross-export duplicate block hashes: 0
```

## Merged Training Export

Current preferred CityJSON training entrypoint:

```text
/home/ubuntu/mc_build_data/exports/patch64_3dbag_cityjson_19_batch_merged_20260530_geomfilter_v1
```

Merge result:

```text
canonical input samples processed: 113,000
canonical accepted after global occupancy_hash dedupe: 112,995
canonical duplicates skipped: 5
raw patch64 samples: 112,995
geometry-filtered patch64 samples: 112,487
geometry rejects: 508 effective_xz_slab
duplicate occupancy hashes in filtered export: 0
duplicate block hashes in filtered export: 0
validate_patches status: passed
split: 101,121 train / 5,733 val / 5,633 test
labels: building + cityjson_voxelized + occupancy_only
```

Visual quality remains suitable for occupancy/structure pretraining: mostly
building shells, roof massing, footprints, and real-world volume priors. It
still has the expected CityJSON bias toward grounded, physically plausible,
real-world buildings and should not be treated as Minecraft block/material data.

Pulled local evidence:

```text
remote_artifacts/dataset_hunt_20260529_latest/3dbag_cityjson_19_batch_merged_20260530/source_contact_sheet.png
remote_artifacts/dataset_hunt_20260529_latest/3dbag_cityjson_19_batch_merged_20260530/patch_contact_sheet.png
remote_artifacts/dataset_hunt_20260529_latest/3dbag_cityjson_19_batch_merged_20260530/filtered_summary.json
remote_artifacts/dataset_hunt_20260529_latest/3dbag_cityjson_19_batch_merged_20260530/filtered_export_validation.json
```

## Promotion Rule

Count 3DBAG/CityJSON samples separately from native Minecraft:

```text
native_minecraft_semantic = block-state/material training
cityjson_voxelized = occupancy/structure pretraining
```

Do not merge CityJSON samples into the primary Minecraft material corpus without
an explicit ablation.

## Bias Mitigation

CityJSON/3DBAG is strong for real-world building massing, but it is biased
toward grounded, civic, rectangular, and physically plausible buildings. It does
not cover many Minecraft-native structural motifs such as floating bases,
elevated treehouse-like builds, fantasy platforms, or deliberately unsupported
forms.

To keep this explicit, `mc_preprocess/augment_structure_variants.py` creates a
separate auxiliary patch export from already validated patch exports. It marks
outputs with:

```text
source_type=structure_augmented
labels += structure_augmented, synthetic_geometry, occupancy_only
```

Supported first-pass variants:

```text
float_y8
elevated_stilts_8
raised_platform_6
floating_island_10
central_trunk_10
```

The smoke test on the four-batch merged CityJSON export produced 512 validated,
duplicate-free patches. These samples should be used only as structure
pretraining or ablation data, not as native Minecraft high-confidence data.

The first full auxiliary run produced:

```text
/home/ubuntu/mc_build_data/exports/patch64_3dbag_cityjson_four_batch_structure_aug40k_20260530_v1
```

It contains 40,000 validated, duplicate-free structure-augmented patches. The
preview shows useful elevated/floating/platform forms, but also many large
slab/box forms inherited from real buildings. Use this as a distribution
widener for structure pretraining, not as a Minecraft style/fine-tune dataset.

Current recommended usage:

```text
primary structure pretrain: 112,487 3DBAG/CityJSON patches
factorized training input: /home/ubuntu/mc_build_data/factorized/patch64_3dbag_cityjson_19_batch_geomfilter_f2f4f8_20260530_occmat512
optional structure ablation: +40,000 synthetic structure variants
optional factorized input: /home/ubuntu/mc_build_data/factorized/patch64_3dbag_cityjson_four_batch_structure_aug40k_f2f4f8_20260530_occmat512
native Minecraft fine-tune: use a separate native Minecraft export
```

Both CityJSON factorized inputs were generated with f2/f4/f8 occupancy
downsamples and validated with `validate_factorized_patches` on 2026-05-30.
Their material vocabulary is only the occupancy placeholder palette, so they
remain structure-only inputs.
