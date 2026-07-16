# Dataset Acquisition Status 2026-05-29

Updated: 2026-05-30 20:35 CST.

Update 2026-05-29 23:30 CST:

- The first scaled 3DBAG CityJSON run is complete and visually checked.
- It fetched 6,706 CityJSON features, accepted 5,000 canonical sparse building
  samples, exported 4,998 64^3 patches, then geometry-filtered this to 4,978
  validated, duplicate-free occupancy-only patches.
- Visual contact sheets are structurally usable: mostly real building shells,
  roof forms, and massing. A small number of sparse/planar cases remain, but the
  geometry filter rejected the clearest slab/point-grid failures.
- These 4,978 examples are counted only as `cityjson_voxelized`
  structure-pretraining data, not native Minecraft material/block-state data.
- Remote disk after this run: 251G total, 184G used, 68G available, 73%.
- Started second isolated 3DBAG batch `3dbag_cityjson_rotterdam_20260529` using
  `run_3dbag_cityjson_batch_20260529.sh`. Initial API paging is healthy; final
  count is pending.
- Added `run_3dbag_cityjson_merge_20260529.sh` for the next step after multiple
  CityJSON batches finish: merge canonical samples with global `occupancy_hash`
  dedupe, validate, export 64^3 patches, geometry-filter, preview, and summarize.

Update 2026-05-30 13:15 CST:

- The second isolated 3DBAG batch `3dbag_cityjson_rotterdam_20260529` completed.
- It fetched 9,182 CityJSON features, accepted 6,000 canonical sparse building
  samples, exported 6,000 64^3 patches, then geometry-filtered this to 5,955
  validated, duplicate-free occupancy-only patches.
- Cross-export summary for 3DBAG scale 1 + Rotterdam:

```text
scale 1 filtered patches: 4,978
Rotterdam filtered patches: 5,955
combined patches: 10,933
unique occupancy hashes: 10,933
unique block hashes: 10,933
cross-export duplicate occupancy hashes: 0
cross-export duplicate block hashes: 0
validation status: passed for both exports
```

- Pulled local previews:
  - `remote_artifacts/dataset_hunt_20260529_latest/3dbag_cityjson_rotterdam_20260529/source_contact_sheet.png`
  - `remote_artifacts/dataset_hunt_20260529_latest/3dbag_cityjson_rotterdam_20260529/patch_contact_sheet.png`
- Visual quality remains suitable for structure pretraining: mostly building
  shells, roof forms, and large-scale massing. A few thin/point-grid-like cases
  remain, so keep the geometry filter and preview review in the loop.

Update 2026-05-30 13:50 CST:

- Built a single merged training export for the completed CityJSON batches:

```text
/home/ubuntu/mc_build_data/exports/patch64_3dbag_cityjson_scale1_rotterdam_merged_20260530_geomfilter_v1
```

- Merge inputs:
  - `/home/ubuntu/mc_build_data/preprocessed/3dbag_cityjson_scale_20260529_v1`
  - `/home/ubuntu/mc_build_data/preprocessed/3dbag_cityjson_rotterdam_20260529_v1`
- Canonical merge result: 11,000 input samples, 10,998 accepted after global
  `occupancy_hash` dedupe, 2 duplicates skipped.
- Patch export result: 10,998 raw patches, 10,933 geometry-filtered patches,
  validation passed, duplicate occupancy/block hashes are 0.
- Pulled merged previews:
  - `remote_artifacts/dataset_hunt_20260529_latest/3dbag_cityjson_scale1_rotterdam_merged_20260530/source_contact_sheet.png`
  - `remote_artifacts/dataset_hunt_20260529_latest/3dbag_cityjson_scale1_rotterdam_merged_20260530/patch_contact_sheet.png`
- Started and continued `3dbag_cityjson_utrecht_20260530`; at 13:49 CST it had
  3,872 fetched features, 6 completed bboxes, and 0 failed bboxes. Final count
  is pending.

Update 2026-05-30 15:15 CST:

- `3dbag_cityjson_utrecht_20260530` completed.
- Utrecht fetched 8,710 features, accepted 6,000 canonical sparse building
  samples, exported 6,000 64^3 patches, and geometry-filtered this to 5,987
  validated, duplicate-free occupancy-only patches.
- Cross-export summary for scale 1 + Rotterdam + Utrecht:

```text
scale 1 filtered patches: 4,978
Rotterdam filtered patches: 5,955
Utrecht filtered patches: 5,987
combined patches: 16,920
unique occupancy hashes: 16,920
unique block hashes: 16,920
cross-export duplicate occupancy hashes: 0
cross-export duplicate block hashes: 0
```

- Built a new preferred merged CityJSON training export:

```text
/home/ubuntu/mc_build_data/exports/patch64_3dbag_cityjson_scale1_rotterdam_utrecht_merged_20260530_geomfilter_v1
```

- Merge result: 17,000 canonical input samples, 16,998 accepted after global
  `occupancy_hash` dedupe, 2 duplicates skipped, 16,920 final geometry-filtered
  patches, validation passed, duplicate occupancy/block hashes are 0.
- `3dbag_cityjson_eindhoven_20260530` is still running; at 15:13 CST it had
  6,767 fetched features and 7 completed bboxes.

Update 2026-05-30 16:20 CST:

- `3dbag_cityjson_eindhoven_20260530` completed.
- Eindhoven fetched 8,739 features, accepted 6,000 canonical sparse building
  samples, exported 6,000 64^3 patches, and geometry-filtered this to 5,983
  validated, duplicate-free occupancy-only patches.
- Four-batch cross-export summary:

```text
scale 1 filtered patches: 4,978
Rotterdam filtered patches: 5,955
Utrecht filtered patches: 5,987
Eindhoven filtered patches: 5,983
combined patches: 22,903
unique occupancy hashes: 22,903
unique block hashes: 22,903
cross-export duplicate occupancy hashes: 0
cross-export duplicate block hashes: 0
```

- Built the new preferred merged CityJSON training export:

```text
/home/ubuntu/mc_build_data/exports/patch64_3dbag_cityjson_four_batch_merged_20260530_geomfilter_v1
```

- Merge result: 23,000 canonical input samples, 22,998 accepted after global
  `occupancy_hash` dedupe, 2 duplicates skipped, 22,903 final geometry-filtered
  patches, validation passed, duplicate occupancy/block hashes are 0.
- Started the next CityJSON acquisition wave in parallel:
  - `3dbag_cityjson_groningen_20260530`
  - `3dbag_cityjson_maastricht_20260530`
  - `3dbag_cityjson_haarlem_20260530`

Update 2026-05-30 16:40 CST:

- Remote host is reachable again via SSH key. Disk is still acceptable:

```text
/dev/vda1 251G total, 191G used, 61G available, 76%
```

- Started additional CityJSON waves to increase throughput while the remote CPU
  is underused during API fetching:
  - wave3: `arnhem`, `enschede`, `tilburg`
  - wave4: `leiden`, `zwolle`, `leeuwarden`
  - wave5: `breda`, `apeldoorn`, `alkmaar`
- There are now 12 active 3DBAG CityJSON city batches. At 16:37 CST, all were
  alive, no failed bboxes were recorded, and active-wave fetched features totaled
  14,171.
- If the 12 active city batches reach the same effective yield as the previous
  four completed batches, the CityJSON structure pool should move from 22,903
  to roughly the 90k range after merge and geometry filtering. This is still
  `cityjson_voxelized` structure-only data, not native Minecraft block/material
  data.
- Added `mc_preprocess/augment_structure_variants.py` for separately tagged
  structural variants. The tool creates validated patch exports with labels such
  as `structure_augmented`, `synthetic_geometry`, `floating_structure_augmented`,
  `raised_platform_augmented`, `support_augmented`, and
  `treehouse_like_augmented`.
- The structure-variant smoke test generated 512 patches from the four-batch
  CityJSON export and passed `validate_patches` with zero errors. This route is
  intended to cover Minecraft-like non-grounded/elevated/fantasy structure
  priors, but it must be counted as auxiliary structure pretraining data, not as
  independent native Minecraft high-confidence examples.

Update 2026-05-30 16:50 CST:

- Built a conservative native Minecraft merged export:

```text
/home/ubuntu/mc_build_data/exports/patch64_native_minecraft_hq_clean_merged_20260530_v1
```

- Result: 9,864 validated patches after excluding `natural`,
  `tree_or_vegetation`, `redstone`, `sculpture`, `vehicle`, `pixel_art`, and
  `flat_art_or_map`, then globally deduping by block hash. Validation passed
  with zero errors.
- Built an augmented native training export:

```text
/home/ubuntu/mc_build_data/exports/patch64_native_minecraft_hq_clean_aug28k_occ_20260530_v1
```

- It reached 18,267 validated patches with occupancy dedupe and zero validation
  errors, but visual preview still showed some base-set contamination.
- Built a stricter geometry/text-filtered native fine-tune candidate:

```text
/home/ubuntu/mc_build_data/exports/patch64_native_minecraft_hq_clean_aug18k_occ_geomfilter_20260530_v1
```

- Result: 11,660 validated patches, zero duplicate occupancy/block hashes, zero
  validation errors. This is currently the safer native Minecraft fine-tune
  candidate. It is still augmented from fewer independent source structures, so
  it should not be reported as 20k+ independent native high-confidence data.
- Started wave6 CityJSON batches with slower fetch pacing to push structure
  pretraining beyond the 100k target range:
  - `3dbag_cityjson_s_hertogenbosch_20260530`
  - `3dbag_cityjson_amersfoort_20260530`
  - `3dbag_cityjson_zaanstad_20260530`

Update 2026-05-30 17:10 CST:

- Added an automatic CityJSON merge watcher:

```text
/home/ubuntu/litai/run_3dbag_cityjson_wait_merge_20260530.sh
```

- The watcher is running and will wait for all 19 CityJSON batches, then build:

```text
/home/ubuntu/mc_build_data/exports/patch64_3dbag_cityjson_19_batch_merged_20260530_geomfilter_v1
```

- At 17:01 CST the 15 active CityJSON batches had 44,254 fetched features, 70
  completed bboxes, 0 failed bboxes, and no new completed batch summaries yet.
- Built and validated a separate Minecraft-like structure augmentation pool from
  the completed four-batch CityJSON export:

```text
/home/ubuntu/mc_build_data/exports/patch64_3dbag_cityjson_four_batch_structure_aug40k_20260530_v1
```

- Result: 40,000 patches, duplicate occupancy/block hashes 0, validation passed,
  labels include `structure_augmented`, `synthetic_geometry`,
  `floating_structure_augmented`, `raised_platform_augmented`,
  `support_augmented`, and `treehouse_like_augmented`.
- Visual preview confirms it adds elevated/floating/platform structures, but it
  also inherits large real-building slab/box shapes. Treat it as auxiliary
  structure pretraining/ablation data, not as final Minecraft aesthetic
  fine-tune data.

Update 2026-05-30 20:35 CST:

- The 19-batch 3DBAG CityJSON merge finished and now meets the requested
  structure-pretraining scale target.
- Final preferred CityJSON structure export:

```text
/home/ubuntu/mc_build_data/exports/patch64_3dbag_cityjson_19_batch_merged_20260530_geomfilter_v1
```

- Result: 112,487 validated 64^3 occupancy-only building patches after geometry
  filtering, duplicate occupancy/block hashes 0, validation errors 0.
- Split: 101,121 train / 5,733 val / 5,633 test.
- Raw merged CityJSON export had 112,995 patches; the geometry filter rejected
  508 `effective_xz_slab` cases.
- Pulled and inspected previews. Quality is suitable for structure pretraining:
  mostly building shells, roof massing, footprints, and real-world volume
  priors. It is not Minecraft block/material/style data.
- The auxiliary Minecraft-like structure augmentation pool remains available:

```text
/home/ubuntu/mc_build_data/exports/patch64_3dbag_cityjson_four_batch_structure_aug40k_20260530_v1
```

- Result: 40,000 validated, duplicate-free structure-augmented patches. This
  can widen structure pretraining/ablation with floating/elevated/platform-like
  forms, but should not be counted as independent native Minecraft data.
- Added and synced two helpers:
  - `mc_preprocess/filter_patch_export_geometry_parallel.py`
  - `mc_preprocess/augment_patch_export_shifts.py`
- Built a conservative native Minecraft shift-augmentation fine-tune pool:

```text
/home/ubuntu/mc_build_data/exports/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_20260530_v1
```

- Result: 30,000 validated patches, duplicate occupancy/block hashes 0,
  validation errors 0, palette size 11,897.
- Split: 29,575 train / 248 val / 177 test.
- This pool was selected from 11,660 stricter native Minecraft patches with
  1,615 underlying source ids. The independent high-confidence native source
  count is therefore still about 11.6k patches, not 30k independent builds.
- Preview quality is mixed but usable for fine-tune: many recognizable Minecraft
  buildings, roofs, towers, interiors, and houses remain, but some sparse,
  top-down, pixel/sculpture-like, or simple planar cases are still present.
- A simple rotate/mirror-only attempt reached only 11,751 unique occupancy
  patches after dedupe, so the translation augmentation is the practical 30k
  train-pool route.
- Remote disk after these runs: `/dev/vda1` 251G total, 215G used, 36G
  available, 86%. The largest cleanup candidates are old raw/intermediate
  Kaggle/Text2MC directories and superseded exports, not Vivado/Xilinx, which
  had already been removed or stopped.

Update 2026-05-30 20:55 CST:

- Frozen the first two-stage training manifest:

```text
DATASET_TRAINING_MANIFEST_2026-05-30.json
```

- Added and ran the remote factorization script:

```text
run_remote_factorize_frozen_datasets_20260530.sh
```

- Factorized native Minecraft fine-tune input is ready and validated:

```text
/home/ubuntu/mc_build_data/factorized/patch64_native_minecraft_hq_clean_shift_aug30k_occ_geomfilter_f2f4f8_20260530_occmat512
patches: 30,000
split: 29,575 train / 248 val / 177 test
material vocab actual: 512
validation: passed, error_count 0
size: about 415M
```

- Factorized CityJSON structure-pretraining input is ready and validated:

```text
/home/ubuntu/mc_build_data/factorized/patch64_3dbag_cityjson_19_batch_geomfilter_f2f4f8_20260530_occmat512
patches: 112,487
split: 101,121 train / 5,733 val / 5,633 test
material vocab actual: 20
validation: passed, error_count 0
size: about 5.8G
```

- Factorized optional structure-augmentation input is ready and validated:

```text
/home/ubuntu/mc_build_data/factorized/patch64_3dbag_cityjson_four_batch_structure_aug40k_f2f4f8_20260530_occmat512
patches: 40,000
split: 37,019 train / 2,618 val / 363 test
material vocab actual: 20
validation: passed, error_count 0
size: about 2.0G
```

- Local evidence pulled under:

```text
remote_artifacts/dataset_hunt_20260529_latest/factorized/
```

- Remote disk after factorization: `/dev/vda1` 251G total, 223G used, 28G
  available, 89%. Do not start another large download until old raw/intermediate
  Kaggle/Text2MC data is removed or moved.

Update 2026-05-29 20:25 CST:

- Added a CityJSON building import route for large civic 3D building datasets,
  starting with 3DBAG.
- 3DBAG pilot used the public `pand` OGC API with small bbox paging and produced
  236 geometry-filtered, validated 64^3 occupancy-only building patches from
  272 fetched features.
- Visual preview is substantially cleaner than Kaggle/Text2MC-style sources for
  structure: mostly real building shells/roof massing, no redstone/pixel-art/tree
  contamination in the checked gallery.
- This data is not native Minecraft block semantics. It should be counted as
  `cityjson_voxelized` structure-pretraining data, not primary Minecraft material
  training data.
- New local/remote files:
  - `mc_preprocess/import_cityjson_buildings.py`
  - `fetch_3dbag_cityjson_20260529.py`
  - `run_3dbag_cityjson_pilot_20260529.sh`
  - `run_3dbag_cityjson_scale_20260529.sh`
  - `run_3dbag_cityjson_batch_20260529.sh`
  - `run_3dbag_cityjson_merge_20260529.sh`

## Goal

Reach 100k high-quality 64^3 Minecraft building examples. Count only validated,
deduplicated, visually usable patches as training candidates. Raw downloads,
noisy exports, and simple augmentations do not count as independent high-quality
source diversity.

## Current Count Posture

Current preferred training posture after the 2026-05-30 20:35 CST update:

| Pool | Count | Use | Caveat |
| --- | ---: | --- | --- |
| 3DBAG CityJSON 19-batch geometry-filtered | 112,487 | Main structure pretraining | Occupancy-only real-world buildings; no Minecraft materials or style. |
| CityJSON-derived structure augmentation | 40,000 | Optional auxiliary structure pretraining/ablation | Synthetic/elevated/platform variants, not independent real data. |
| Conservative native Minecraft clean source pool | 11,660 | Independent native fine-tune source basis | Still below the 20k-30k independent native target. |
| Native Minecraft shift-augmented pool | 30,000 | Practical fine-tune training pool | Augmented from the 11,660 source pool and 1,615 source ids; keep val/test unaugmented for honest evaluation. |

Recommended next training split:

```text
structure pretrain: 112,487 CityJSON patches
optional structure ablation: +40,000 structure-augmented patches
native fine-tune: 30,000 native shift-augmented patches
evaluation: unaugmented native val/test from the conservative source pool
```

The project has reached the 100k+ structure-data goal. It has also reached a
30k native fine-tune training pool through augmentation, but it has not reached
20k-30k independent high-confidence native Minecraft builds.

| Source | Status | Candidate count | Quality note |
| --- | ---: | ---: | --- |
| Existing 64^3 main set | available | 8,546 | Good enough for route validation, but mostly augmented from fewer real structures. |
| HF GrabCraft high-confidence | exported, validated | 1,817 | Best new candidate. Visual preview is mostly buildings, with some tree/flat/blueprint-like contamination. |
| Kaggle `imimpossible` high-confidence | exported, validated | 77 | Usable only as a small candidate set; preview still has terrain/flat oddities. |
| Repurposed Structures selected | exported, validated | 80 | Native mod structures, but small and includes warnings/redstone/natural labels. |
| YUNG extra structures | exported, validated | 40 | Small auxiliary set; many structure-mod pieces are not full buildings. |
| Modrinth structure mods curated | exported, validated | 32 auxiliary | Curated filter is now reproducible in `run_modrinth_structure_mods_20260529.sh`; stricter project-slug caps reduce 34 to 32. Preview still has partial/tall-slice contamination, so keep auxiliary for now. |
| Schemcraft full audit | audited only | not promoted | 206 parsed, p64 audit had 4 whole_clean + 69 large_crop; no promoted high-confidence export yet. |
| 3DBAG CityJSON scale 1 | exported, validated | 4,978 structure-only | Clean building occupancy/roof-massing data after geometry filter; no Minecraft block semantics. |
| 3DBAG CityJSON Rotterdam | exported, validated | 5,955 structure-only | Cross-export duplicate-free against scale 1; similar occupancy-only building quality. |
| 3DBAG CityJSON merged scale1+Rotterdam | exported, validated | 10,933 structure-only | Preferred current training entrypoint for CityJSON structure pretraining. |
| 3DBAG CityJSON Utrecht | exported, validated | 5,987 structure-only | Cross-export duplicate-free against earlier CityJSON batches; visual quality acceptable. |
| 3DBAG CityJSON merged scale1+Rotterdam+Utrecht | exported, validated | 16,920 structure-only | Preferred current training entrypoint for CityJSON structure pretraining. |
| 3DBAG CityJSON Eindhoven | exported, validated | 5,983 structure-only | Cross-export duplicate-free against earlier CityJSON batches; visual quality acceptable. |
| 3DBAG CityJSON merged four-batch | exported, validated | 22,903 structure-only | Preferred current training entrypoint for CityJSON structure pretraining. |
| 3DBAG CityJSON merged 19-batch | exported, validated | 112,487 structure-only | Current preferred structure-pretraining entrypoint; geometry-filtered and duplicate-free. |
| CityJSON structure augmentation | exported, validated | 40,000 auxiliary | Optional structure prior widening; not native Minecraft data. |
| Native Minecraft clean source pool | exported, validated | 11,660 native | Current conservative independent source basis for fine-tune. |
| Native Minecraft shift-augmented | exported, validated | 30,000 train pool | Current practical fine-tune pool; augmented from 11,660 selected patches. |

Conservative validated candidate total including existing set:

```text
8,546 + 1,817 + 77 + 80 + 40 = 10,560
```

If the Modrinth curated auxiliary export is counted, the mechanical validated
total becomes 10,592, but it should not be merged into the primary pool until
preview quality improves.

This is still far below 100k. The useful conclusion is that strict quality
filters collapse raw source counts aggressively.

Latest full mechanical cross-export summary after adding Text2MC `.schem`,
Krushnadere H5, and `ripvaibhav/mc-data`:

```text
/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529/current_cross_export_dedupe_strict_candidates_full_latest_20260529.json

total patches: 11,324
unique block hashes: 11,318
unique occupancy hashes: 10,844
cross-export duplicate block hashes: 6
cross-export duplicate occupancy hashes: 344
```

This is the current machine-validated strict-candidate count, not the achieved
high-quality count. Preview/manual triage remains the bottleneck.

Separately, the CityJSON structure-pretraining pool is now:

```text
3DBAG 19-batch raw merged patches: 112,995
3DBAG 19-batch geometry-filtered patches: 112,487
CityJSON-derived auxiliary structure augmentation: 40,000
Primary structure-pretraining pool: 112,487
Structure plus optional auxiliary pool: 152,487
```

The native Minecraft pool is now:

```text
conservative independent source patches: 11,660
underlying source ids: 1,615
shift-augmented fine-tune training pool: 30,000
```

Do not treat `112,487 + 30,000` as one homogeneous Minecraft block dataset.
They should be staged as structure pretrain followed by native fine-tune.

## Running Remote Jobs

Remote host:

```text
ssh -p <PORT> <USER>@<CPU_HOST>
```

Disk at 2026-05-29 14:49 CST:

```text
/dev/vda1 251G total, 167G used, 84G available, 67%
```

The remote `/tools/Xilinx` Vivado tree was removed after confirming it occupied
about 49GB and the user had allowed deleting remote Vivado if disk became tight.
This recovered enough headroom for the active Kaggle import/audit jobs.

Disk at 2026-05-29 15:13 CST:

```text
/dev/vda1 251G total, 175G used, 77G available, 70%
```

Disk at 2026-05-29 15:59 CST:

```text
/dev/vda1 251G total, 179G used, 73G available, 72%
```

Disk at 2026-05-29 16:26 CST:

```text
/dev/vda1 251G total, 181G used, 71G available, 73%
```

Disk at 2026-05-29 23:26 CST:

```text
/dev/vda1 251G total, 184G used, 68G available, 73%
```

Remote jobs:

| Job | PID | Status | Output |
| --- | ---: | --- | --- |
| 3DBAG CityJSON Rotterdam batch | 976758 | running | `/home/ubuntu/mc_build_data/logs/3dbag_cityjson_rotterdam_20260529.log`; isolated batch paths under `3dbag_cityjson_rotterdam_20260529` |
| Kaggle `shauncomino/minecraft-builds-dataset` download | 888034 | finished | `/home/ubuntu/mc_build_data/external/kaggle_text2mc_20260529/minecraft-builds-dataset.zip`, 15,683,736,301 bytes, zip integrity OK |
| Kaggle postprocess watcher | 891536 | running | H5 import/audit/export done; schematic-like `.schem` extraction done; `.schem` import/audit now running |
| Kaggle `shauncomino` H5 high-confidence watcher | 917156 | finished | strict H5 high-confidence export/validation/preview complete: 77 patches |
| Kaggle `shauncomino` schematic high-confidence watcher | 923956 | finished | strict `.schem` high-confidence export/validation/preview complete: 29 patches |
| Kaggle `krushnadere/processed-minecraft-builds-credit-to-text2mc` | 906362 | finished | strict H5 high-confidence export/validation/preview complete: 105 patches |
| Kaggle `ripvaibhav/minecraft-structures` small probe | 916295 | finished | strict export/validation/preview complete: 263 patches, but source quality and terms caveats remain |
| Kaggle small schema probe | 930581 | finished | schema reports complete for four small candidates |
| Kaggle `ripvaibhav/mc-data` small probe | 938346 | finished | parsed 3,033 of 3,106 schematic-like files; strict export/validation/preview complete: 258 patches |
| Mesh Objaverse pilot | 952191 | running | generic mesh-to-canonical importer is validated; Objaverse metadata scan/download is running through local proxy |
| Modrinth structure mods rerun | 910921 | finished | corrected extractor now handles both `data/**/structures/*.nbt` and `data/**/structure/*.nbt`; curated export is reproducible |

### Kaggle Shauncomino Status Update

The large Kaggle archive is now downloaded and readable:

| Field | Count |
| --- | ---: |
| Zip members | 39,330 |
| H5 files | 11,092 |
| schematic-like `.schem` files | 28,235 |
| metadata CSV files | 1 |
| `tok2block.json` files | 1 |
| world-save `level.dat` files | 0 |

The H5 import/audit/export completed:

```text
H5 import: processed=11,092 accepted=7,371 rejected=3,721
H5 audit: whole_clean=295, large_crop=515, reject=6,561
H5 wide body-grid export: 8,610 validated patches
H5 strict high-confidence export: 77 validated patches
```

The wide body-grid export is not training-approved as-is. Its validated
manifest still contains many negative/noisy labels (`redstone`, `natural`,
`tree_or_vegetation`, `sculpture`, `vehicle`) and visual preview shows many
point-grid facades, flat projections, terrain chunks, and schematic slices.

The strict H5 high-confidence export is mechanically clean and validation
passed, but preview quality is still mixed. Treat it as a small candidate set
requiring a second visual/metric filter, not as 77 guaranteed high-quality
training examples.

The `.schem` branch is larger and still running:

```text
schem files extracted=28,235
schem import progress at 14:49 CST: processed=4,000 accepted=3,536
schem import progress at 15:13 CST: processed=11,750 accepted=10,509 rejected=1,241
schem import progress at 15:59 CST: processed=22,750 accepted=18,434 rejected=4,316
schem import final at 16:25 CST: processed=28,235 accepted=21,811 rejected=6,424
```

A new watcher `run_kaggle_text2mc_schem_highconf_watch_20260529.sh` is running
on the remote host. It will export/validate/preview a strict `.schem` subset
after audit finishes.

The `.schem` audit/export completed:

```text
schem audit source_total: 21,811
audit decisions: whole_clean=69, large_crop=247, reject=21,495
strict high-confidence export: 29 patches
validation: passed, error_count=0
duplicate occupancy/block hashes inside export: 0
```

This is the most important negative result from the Kaggle run. The largest
known native Kaggle source parses at scale, but the strict building filter
collapses it to a tiny candidate set. Preview still shows mixed quality: a few
useful 3D buildings, but many front-view drawings, flat plans, terrain/natural
blocks, or sparse decorative structures.

## Completed Remote Results Since 12:56

### Modrinth Structure Mods

The first extractor missed singular `data/**/structure/*.nbt` paths. After the
rerun:

| Stage | Count |
| --- | ---: |
| NBT files extracted from selected open Modrinth jars | 5,044 |
| Imported canonical sparse structures | 3,467 |
| Raw high-confidence export | 85 |
| Raw curated export, manual one-off | 34 |
| Reproducible curated export | 32 |

The corrected source is promising as a license-traceable native-Minecraft
source, but raw structure-mod exports are still noisy: many files are partial
assemblies, towers, walls, dungeon rooms, or repeated modular pieces rather than
complete standalone buildings. The curated filter now lives in
`run_modrinth_structure_mods_20260529.sh` as `curate_manifest` and
`export_curated`, so future Modrinth runs are reproducible.

### Kaggle Candidate Probe

Lightweight metadata/file-list probes found additional small candidates:

| Source | Size | Why it matters | Caveat |
| --- | ---: | --- | --- |
| `bsig128/minecraft-dataset-for-ml` | 160MB | Many small `.npz` build files, including explicit augmentation variants | likely already augmented heavily; unknown schema/license until downloaded |
| `ripvaibhav/minecraft-structures` | 68MB | Direct `.schem/.schematic/.litematic` files with building-like names | includes Abfielder/mcbuild-derived files; source terms and license need strict labeling |
| `namnguyen253/minecraft-schematics` | 13MB | H5 split files plus `collapsed_to_originals.json`; likely Text2MC-adjacent | small and may duplicate existing Text2MC sources |
| `ripvaibhav/minecraft-npz` | 0.4MB | tiny NPZ bundle, cheap to inspect | probably too small for scale |
| `ripvaibhav/mc-data` | 67MB | direct `.schem/.schematic/.litematic` files | names show Abfielder/mcbuild-derived content; likely noisy and source-terms-sensitive |
| `zwniff/mc-chunks` | 359MB dataset listing, but includes a 2.1GB `.pt` file | voxel/chunk-style data could support occupancy priors | likely chunk data, not centered buildings; schema/license must be checked before download |
| `pi1lot/minecraft-chunks` | 1.5MB | cheap to inspect | chunk CSVs, probably not building data |

Do not start these downloads until the two active Kaggle jobs finish or disk is
freed. They are useful low-cost probes, not likely 100k-scale sources.

Exception: `ripvaibhav/minecraft-structures` was started as a small 65MB probe
because Kaggle metadata reports CC0-1.0 and it contains direct schematic-like
files. File names already show Abfielder and mcbuild.org origins, so it must be
kept source-labeled and treated as a small probe, not a primary source. It must
still pass parse/audit/export/preview before counting.

The `ripvaibhav/minecraft-structures` probe completed:

```text
raw files: 3,154
parsed canonical samples: 3,081
strict exported patches: 263
validation: passed, error_count=0
occupancy duplicate hashes inside export: 50
source flags: Abfielder=1,140 files, mcbuild=1,961 files
```

Preview quality is mixed: many building-like names resolve to thin facades,
single-view projections, or simple schematic slabs. Keep this as an auxiliary
candidate until a stricter thickness/3D-volume filter is added.

The `krushnadere/processed-minecraft-builds-credit-to-text2mc` H5 pipeline also
completed:

```text
H5 import accepted: 34,428
audit decisions: whole_clean=361, large_crop=839, reject=33,228
strict high-confidence export: 105 patches
validation: passed, error_count=0
occupancy duplicate hashes inside export: 11
```

Preview quality is close to the shauncomino/Text2MC H5 branch: a few usable 3D
buildings, but many flat plans, terrain blocks, and single-view building
projections. Treat the 105 patches as candidates requiring visual/metric
second-stage filtering, not as guaranteed high-quality examples.

Kaggle API search at 2026-05-29 14:19 CST confirms the native-Minecraft public
dataset pool is shallow. The meaningful hits are mostly Text2MC-derived H5
bundles, small schematic/litematic bundles, or chunk/voxel datasets. There is
not an obvious additional native Kaggle source that can by itself close the gap
to 100k high-quality 64^3 building examples.

Kaggle public API was checked again at 2026-05-29 15:08 CST. Relevant hits are
still the same small set:

```text
shauncomino/minecraft-builds-dataset                      15.68GB MIT, largest native candidate
imimpossible/minecraft-builds-processed                   222MB MIT, Text2MC-like processed data
krushnadere/processed-minecraft-builds-credit-to-text2mc  1.78GB MIT, Text2MC-derived H5
bsig128/minecraft-dataset-for-ml                          160MB unknown license, NPZ/build bundle
namnguyen253/minecraft-schematics                         13MB unknown license, small H5 bundle
ripvaibhav/minecraft-structures                           68MB CC0 on Kaggle, source terms caveat
zwniff/mc-chunks                                          359MB MIT, chunk/voxel data not centered buildings
```

This supports the current direction: finish the large shauncomino `.schem`
branch, then treat the rest as probes or auxiliary data rather than expecting a
single additional Kaggle dataset to solve the 100k target.

Hugging Face API search found one small-looking `assskelad/minecraftbuildings`
candidate and the Dream-Cubed family (`DreamCubedHuman`,
`DreamCubedHumanSample`, `DreamCubedNatural`). Dream-Cubed is still the better
large native-like fallback than generic mesh voxelization, but its licensing,
chunk boundaries, and terrain/context contamination require a separate pilot.

### New Reproducibility Helpers

| File | Purpose |
| --- | --- |
| `run_kaggle_text2mc_highconf_watch_20260529.sh` | Waits for the large `shauncomino` H5 audit and runs strict high-confidence export, validation, and preview without overwriting the wider body-grid export. |
| `run_kaggle_small_structure_probe_20260529.sh` | Downloads/imports/audits/exports a small Kaggle schematic candidate, defaulting to `ripvaibhav/minecraft-structures`. |
| `mc_preprocess/summarize_patch_exports.py` | Summarizes multiple patch exports and reports cross-export block/occupancy/source duplicates. Smoke test passed on GrabCraft + imimpossible + Modrinth curated. |
| `run_kaggle_text2mc_schem_highconf_watch_20260529.sh` | Waits for the large `shauncomino` `.schem` audit and runs strict high-confidence export, validation, preview, and summary. |
| `run_kaggle_candidate_schema_probe_20260529.sh` | Downloads small Kaggle candidates and writes schema/file-layout reports only; it intentionally does not import or promote unknown data. |
| `mc_preprocess/build_quality_triage_manifest.py` | Builds a JSONL triage manifest from patch exports and preview indexes for human or multi-view model quality labeling. |

## Current Strict Candidate Audit

A cross-export summary was written to:

```text
/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529/current_cross_export_dedupe_strict_candidates_20260529.json
```

It includes the existing baseline plus currently strict/exported candidate
sets, not the noisy H5 wide body-grid export.

```text
total patches: 10,932
unique block hashes: 10,926
unique occupancy hashes: 10,742
cross-export duplicate block hashes: 6
cross-export duplicate occupancy hashes: 179
```

Important caveat: this is a mechanically validated strict-candidate count, not
the achieved high-quality target. Manual preview shows GrabCraft, Text2MC H5,
Ripvaibhav, and Modrinth curated still contain flat projections, thin facades,
terrain slices, or modular fragments. The next filter should penalize very thin
X/Z thickness, single-view facade behavior, huge 2D planes, and excessive
terrain/vegetation despite building labels.

### Patch Geometry Filter Pilot

A first patch-level geometry filter was added in
`mc_preprocess/filter_patch_export_geometry.py` and tested on the three noisy
new exports:

| Source | Input patches | Accepted after filter | Validation | Note |
| --- | ---: | ---: | --- | --- |
| GrabCraft high-confidence | 1,817 | 1,809 | passed | Only 8 rejected; preview still contains many point-grid/facade examples. |
| Ripvaibhav high-confidence | 263 | 260 | passed | Only 3 rejected; preview still contains many single-view projections. |
| Text2MC H5 high-confidence | 77 | 77 | passed | No rejects; preview still mixed. |

A second filter pass added a "90% effective slice thickness" metric to catch
multi-layer facades/slabs. It validated successfully, but still only removed a
small number of samples:

| Source | Input patches | Accepted after filter v2 | Validation | Main reject reason |
| --- | ---: | ---: | --- | --- |
| GrabCraft high-confidence | 1,817 | 1,795 | passed | dominant slices and effective slabs |
| Ripvaibhav high-confidence | 263 | 255 | passed | effective slabs |
| Text2MC H5 high-confidence | 77 | 74 | passed | effective slabs |
| Krushnadere H5 high-confidence | 105 | 102 | passed | effective slabs |

The result is useful negative evidence: simple bbox thickness, axis-slice, and
plane-projection thresholds are not enough. Even effective-thickness metrics
are too weak for Text2MC-style point-grid building drawings. The next quality
filter should use stronger signals: local voxel adjacency,
surface/solid-shell coherence, multi-view image classification, or a small
human-labeled preview classifier.

Pilot report:

```text
/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529/geometry_filter_pilot_20260529.jsonl
/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529/geometry_filter_effective_pilot_20260529.jsonl
```

A preview-backed triage manifest now exists for the current noisy candidate
pool:

```text
/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529/quality_triage_preview_candidates_with_schem_20260529.jsonl
/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529/quality_triage_preview_candidates_with_schem_20260529.summary.json
```

It contains 193 preview rows across GrabCraft, Text2MC H5, Text2MC `.schem`,
Krushnadere H5, Ripvaibhav, and Modrinth curated exports. This is intended as
the seed set for a small human-labeled or multi-view classifier quality gate.

### Additional Kaggle Small Candidate Results

The small candidate schema/import probe completed after the 16:32 status:

| Source | Raw/schema result | Promoted result | Note |
| --- | --- | ---: | --- |
| `bsig128/minecraft-dataset-for-ml` | 93,448 `.npz` files, each apparently 32^3 with explicit augmentations | not promoted | Potential occupancy/block-id pretraining pool; block-id mapping and license need review. |
| `namnguyen253/minecraft-schematics` | 4,462 H5 files + JSON metadata | not promoted yet | Likely Text2MC-like; needs H5 import if we want another noisy native-like pass. |
| `ripvaibhav/minecraft-npz` | one small NPZ-like array set | not promoted | Too small / schema-specific. |
| `ripvaibhav/mc-data` | 3,106 `.schematic/.schem/.litematic` files | 258 strict patches | CC0 on Kaggle page, but filenames indicate Abfielder/mcbuild provenance; preview and source terms remain caveats. |

`ripvaibhav/mc-data` detailed counts:

```text
raw files: 3,106
parsed/accepted canonical samples: 3,033
audit: whole_clean=754, large_crop=241, reject=2,038
strict exported patches: 258
validation: passed
duplicate occupancy hashes inside export: 50
```

The mechanical strict pool increases by 258 patches from this source, but it
should still go through preview/manual triage before being counted as truly
high-quality.

### Mesh Voxelization Implementation Status

A generic mesh voxelization importer now exists:

```text
mc_preprocess/import_mesh_voxels.py
run_mesh_objaverse_pilot_20260529.sh
```

It converts `.obj/.ply/.stl/.glb/.gltf/.dae/.off` meshes to canonical sparse
64^3 samples with `source_type=mesh_voxelized` and
`labels=["building","mesh_voxelized","occupancy_only"]` when selected as a
building source. `export_patches.py` now preserves mesh provenance fields such
as `source_type`, `source_path`, `uid`, and voxelization settings in patch
manifests.

Remote smoke test passed end to end on a synthetic OBJ house:

```text
OBJ -> canonical npz -> mc_preprocess.validate pass
canonical -> patch64 export -> validate_patches passed
preview images generated
```

This proves the pipeline mechanics, not data quality. It is not counted toward
the training target.

Objaverse pilot status:

```text
venv: /home/ubuntu/mc_build_data/venvs/mesh_voxel
proxy: local xray HTTP 127.0.0.1:10809
job: /home/ubuntu/mc_build_data/jobs/mesh_objaverse_pilot_20260529.pid
log: /home/ubuntu/mc_build_data/logs/mesh_objaverse_pilot_20260529.log
target: scan 8 metadata shards, download up to 40 keyword/CC-like candidates, export up to 20 accepted patches
```

Early finding: Objaverse LVIS categories are not a good building selector.
Keyword hits in LVIS are mostly `clock_tower`, `water_tower`, `birdhouse`,
`dollhouse`, and similar categories. The active pilot therefore scans metadata
shards by title/tags/license keywords instead. Download speed through
Hugging Face/Xet is slow, so this route should remain an auxiliary slow lane.

Kaggle mesh search status:

```text
/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529/kaggle_mesh_search_20260529.txt
```

The most relevant-looking Kaggle result,
`angevalli/3d-computer-vision-building-paris-amsterdam-pompei`, was downloaded
and inspected. It contains only 10 `.jpg` images, no mesh files, and is not
usable for mesh voxelization.

### New Large Native/Native-Like Candidate

Dream-Cubed appeared during source search as a serious scale candidate:

| Source | Value | Caveat |
| --- | --- | --- |
| HF `dream-cubed/DreamCubedHuman` | 133GB Minecraft voxel data from human-authored maps; potentially millions of 32^3 chunks | CC-BY-NC-4.0, not 64^3 whole-building examples, likely chunk/terrain/context data rather than curated standalone buildings |
| HF `dream-cubed/DreamCubedNatural` | large procedural/natural Minecraft voxel corpus | natural terrain is not the building target; useful only for pretraining or background priors |

This is a better fallback than generic mesh voxelization if the goal is
Minecraft block grammar, but it is non-commercial and needs a separate importer
and quality filter.

## Source Decisions

### Native Minecraft First

Keep prioritizing native Minecraft data:

1. Treat `shauncomino/minecraft-builds-dataset` as processed: both H5 and
   `.schem` branches are high-noise and low strict yield.
2. Treat `krushnadere` only as a small Text2MC supplement; it produced 105
   strict H5 candidates and appears quality-mixed.
3. Process selected open Modrinth structure mods; these are native NBT and likely cleaner than mesh voxelization.
4. Evaluate Dream-Cubed Human as a native-like voxel fallback if Kaggle does not
   produce enough quality building examples.
5. Revisit Schemcraft only with stricter high-confidence export and manual preview.

### Mesh Voxelization

Mesh-to-voxel should be auxiliary, not a replacement. It can help occupancy
pretraining, but it will not preserve Minecraft material grammar, block-state
semantics, or authored Minecraft style. Use it after native sources are running
or exhausted.

## Immediate Next Checks

1. Freeze a dataset manifest for the current two-stage recipe:
   CityJSON 112,487 structure pretrain, optional +40,000 structure augmentation,
   then 30,000 native Minecraft shift-augmented fine-tune.
2. Keep the conservative native unaugmented val/test splits as the primary
   quality signal. Do not report augmented train-pool metrics alone.
3. Before starting another large acquisition, reclaim disk by deleting or moving
   superseded Kaggle/Text2MC raw and intermediate data. Current free space is
   only about 36G.
4. If more independent native data is still required, prioritize cleaner native
   NBT/schematic/mod/world sources and Dream-Cubed Human sampling over generic
   mesh voxelization. Mesh/CityJSON data should remain structure-only.
5. Build a small preview-based reject classifier or manual triage pass for the
   native pool to remove remaining sparse/top-down/pixel/sculpture-like cases.
6. Run a first training smoke test rather than continuing to chase raw counts:
   structure pretrain, native fine-tune, then compare against a native-only
   baseline and an auxiliary-structure ablation.
