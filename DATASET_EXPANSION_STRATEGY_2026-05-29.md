# Dataset Expansion Strategy 2026-05-29

## Objective

Build a training-usable Minecraft structure corpus that can eventually reach
100k high-quality 64^3 examples.

The target is high-quality training data, not raw download count. Every source
must pass the same gates before it can be promoted:

1. Raw files are traceable to a source and license/terms note.
2. Files parse into canonical sparse samples while preserving block states.
3. Building-body audit accepts the samples as building-like.
4. 64^3 patch export validates with zero structural errors.
5. Visual galleries show useful architectural content, not terrain, vehicles,
   redstone machines, sculptures, pixel art, or repeated near-duplicates.

## Current Baseline

The best current 64^3 factorized training set is:

```text
/home/ubuntu/mc_build_data/factorized/patch64_hq_nowarn_aug10k_v1_occmat512
```

It has 8,546 patches, but most train examples are geometry augmentations from a
much smaller set of real whole-building sources. It is enough for route
validation, not enough for robust generation.

## Source Priority

### Tier 1: Native Minecraft Sources

These keep the strongest domain match and should be tried first.

| Source | Expected value | Current action | Risk |
| --- | --- | --- | --- |
| Kaggle `shauncomino/minecraft-builds-dataset` | Largest known native candidate; Kaggle metadata says 40k builds/projects, 16.15GB, MIT | Download on CPU host after Kaggle API credentials are available; inspect file layout; import schematic-like files first; add world-save importer only if needed | Mixed formats, unfinished/noisy builds, possible world-save extraction work |
| Existing rom1504/full pool | Already processed | Keep as baseline/reference | Already mostly exhausted by strict filters |
| CraftAssist houses | Clean but simple | Already integrated; useful for small-house diversity | Low complexity, style bias |
| MineColonies schematics | Native and license-traceable | Already integrated; consider newer upstream branches later | Utility-building style bias |
| Schemcraft | Public `.schem` pages, good direct format | Already partially scraped; only continue with slow, respectful requests and source notes | Small scale; generated-looking or non-building pages |
| Schemat.io / CrabMatica / Minemev / MineSchematic | Native schematic/litematic portals | Treat as manual/terms review before any crawler | Terms, rate limits, noisy technical/redstone content |
| GitHub schematic repos | Best for license traceability | Search/download only repos with explicit license and actual `.schem/.schematic/.nbt/.litematic` files | Low volume |
| Dream-Cubed Human | Large Minecraft voxel corpus from human-authored maps; much closer to our domain than generic mesh voxelization | Probe only after current Kaggle downloads finish or disk is freed; build a 32^3 chunk importer and visual audit before any training use | CC-BY-NC-4.0, not 64^3 whole-building examples, chunk boundaries and terrain/context contamination |

Do not bulk-crawl sites whose terms prohibit automated retrieval. Abfielder is
useful for manual inspection, but its terms prohibit automated data gathering,
so it should not be used as a crawler source without permission.

### Tier 2: 3D Building Meshes

Mesh-derived data is useful as auxiliary structure pretraining data, not as a
drop-in replacement for native Minecraft builds.

| Source | Expected value | Current action | Risk |
| --- | --- | --- | --- |
| Objaverse 1.0 | Large open 3D corpus; filter by building/house/castle/tower tags | Pilot 200-500 CC-BY objects, voxelize to occupancy only, audit metrics and galleries | Many objects are not buildings; mesh voxelization can create solid sculptures |
| BuildingNet | Exterior building meshes with part labels | Request/download if access is practical; pilot voxelization | Access form, exterior-only geometry, scale normalization |
| 3D-FRONT / 3D-FUTURE | Indoor scenes and furniture | Lower priority for current exterior building target | Indoor/furniture domain mismatch |
| City/building footprint datasets | Can generate massing priors | Use only as pretraining/control data | Too coarse, no Minecraft block/material grammar |

Mesh-derived samples must be marked as synthetic/mesh_voxelized and should not
be mixed into the primary training set without a separate ablation. The likely
best use is:

```text
mesh occupancy pretrain -> native Minecraft fine-tune
```

## Acceptance Gates

Promote a source to training only if a pilot passes:

```text
parse_success_rate >= 80% for schematic-like files
strict whole_clean accepted count is meaningful
duplicate occupancy/block hashes are low
visual gallery has mostly building-like examples
metric distribution improves or complements the current dataset
```

For 100k, count accepted patches only after source-level dedupe. Augmentations
may help train stability but do not count as independent source diversity.

## Immediate Work Order

1. Set up remote CPU host status and disk monitoring.
2. Prepare Kaggle/text2mc download path and record that Kaggle credentials are
   required if the API blocks anonymous download.
3. Run a small import/audit over existing GitHub candidate downloads to verify
   current litematic parsing still works on the CPU host.
4. Build a Kaggle file-layout report after the archive is downloaded.
5. If Kaggle contains world saves, implement a separate world-save extraction
   pass instead of forcing those files through the schematic importer.
6. Run an Objaverse/BuildingNet voxelization pilot only after the native
   Minecraft pilot is either running or blocked.

## Promotion Outputs

Each source should produce:

```text
external/<source>/
preprocessed/<source>_v1/
audits/<source>_v1_p64/
exports/patch64_<source>_strict_v1/
factorized/patch64_<source>_strict_v1_occmat512/
reports/source_quality_<source>.json
```

No source should be merged into the main corpus until these outputs exist and
the gallery has been visually checked.
