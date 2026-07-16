# Mesh Voxelization Pilot 2026-05-29

## Purpose

Evaluate whether non-Minecraft 3D building models can add useful structure
priors for Minecraft generation.

This is not a replacement for native Minecraft data. It is a pretraining or
auxiliary-data route:

```text
mesh occupancy pretrain -> native Minecraft fine-tune
```

## Acceptance Criteria

A mesh source is useful only if voxelized samples:

- look like buildings at 64^3 resolution;
- preserve exterior massing, roofs, towers, courtyards, and openings;
- are not mostly solid sculptures;
- have structure metrics that complement the native Minecraft distribution;
- can be kept separate from native data with clear provenance tags.

## Pilot Sources

Initial candidates:

1. Objaverse objects filtered by architecture/building keywords and permissive
   licenses.
2. BuildingNet if access is practical.
3. Small hand-curated mesh packs with explicit licenses.

Avoid starting with indoor/furniture-heavy datasets unless the goal changes to
interior layout generation.

## Voxelization Procedure

For each mesh:

1. Normalize to a 64^3 bounding cube with a small margin.
2. Voxelize occupied surface and optional solid fill as separate channels.
3. Keep occupancy-only canonical samples first.
4. Assign synthetic block palette entries only after geometry quality is useful.
5. Write metadata:

```text
source_type=mesh_voxelized
source_dataset=<dataset>
source_url=<url or object id>
source_license=<license>
voxelization_mode=surface|solid|shell
```

## Risk Controls

- Do not mix mesh-derived data into the main native corpus by default.
- Keep synthetic splits separate.
- Evaluate native-only, mesh-pretrain+native-finetune, and mixed training as
  separate experiments.
- Track whether mesh data worsens `largest_component_ratio` and
  `height_envelope_void_ratio`.

## Minimal Remote Pilot

The first pilot should target 200-500 meshes, not a huge crawl.

Expected outputs:

```text
/home/ubuntu/mc_build_data/external/mesh_pilot_<source>/
/home/ubuntu/mc_build_data/preprocessed/mesh_pilot_<source>_canonical/
/home/ubuntu/mc_build_data/audits/mesh_pilot_<source>_p64/
/home/ubuntu/mc_build_data/reports/mesh_pilot_<source>_quality.json
```

Do not promote the route until a gallery is visually checked.
