# LitAI Unified Data Format

Schema version: `litai.unified_sample.v1`

The unified format is a manifest of sparse Minecraft building samples. P2 starts by adapting existing patch exports; later phases add richer semantic/support/action data without dropping original block IDs.

## Manifest

`manifests/<version>/manifest.json`:

- `schema_version`: `litai.unified_manifest.v1`
- `version`: dataset version name
- `source_export_dir`: source patch export path
- `patch_size`: patch grid size
- `seed`: deterministic selection seed
- `splits`: sample counts by train/val/test
- `samples`: unified sample records
- `rejected`: filtered source rows and reasons
- `config`: preparation config and thresholds
- `content_hash`: SHA-256 of stable manifest content

## Sample Record

Required fields:

- `metadata`: source, license, size, orientation, style, use, split, labels, source group
- `blocks`: sparse npz path, `coords`, `block_ids`, palette path, non-air and air ratio
- `semantic`: sparse npz path, `semantic_ids`, mapping path, class counts
- `support`: metrics-only in P2; deterministic support graph is added later
- `actions`: reserved for P6
- `previews`: top/front/side/section PNG paths
- `quality`: P2/P4 metrics and filter reasons

## Sparse Sample NPZ

Each sample file contains:

- `coords`: int16 array shaped `(N, 3)` in `(x, y, z)` order
- `block_ids`: int32 array shaped `(N,)`, preserving source export palette IDs
- `semantic_ids`: int16 array shaped `(N,)`
- `patch_size`: int16 one-value array

## Semantic Classes

Current P2 mapping is configurable code-backed bootstrap logic:

| ID | Class |
|---:|---|
| 0 | air |
| 1 | structure |
| 2 | wood |
| 3 | glass |
| 4 | door_window |
| 5 | stair_slab |
| 6 | roof |
| 7 | terrain |
| 8 | vegetation |
| 9 | liquid |
| 10 | light_detail |
| 11 | redstone |
| 12 | other |

P2 keeps the original block palette in `palette/global_palette.json`; semantic mapping is an additional view, not a replacement.
