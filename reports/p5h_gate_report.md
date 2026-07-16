# P5-H Gate Report

- Overall: `FAIL`
- P6 training release: `FAIL`

| Gate | Status | Evidence |
|---|---|---|
| 1 dataset scale/no leakage | PASS | splits `{'test': 50, 'train': 300, 'val': 50}`; scale PASS; source-group deterministic split used; explicit near-duplicate scan remains to be materialized |
| 2 end-to-end export | PASS | round-trip `True`, score `0.9282979645294389` |
| 3 overlap tiling/seam | PASS | seam `{'internal_roof_continuity': 1.0, 'internal_wall_continuity': 1.0, 'passes': True, 'roof_delta': 0.0, 'seam_roof_continuity': 1.0, 'seam_wall_continuity': 1.0, 'wall_delta': 0.0}` |
| 4 planner stability | PASS | 50-seed score proxy `{'count': 50, 'max': 0.9345598473785859, 'mean': 0.9288619418960614, 'min': 0.9222727272727274, 'std': 0.003421634041672903}` |
| 5 beats baselines | FAIL | lead `0.009347210526910676`, required `>0.06468948384127086` |
| 6 license compliance | FAIL | verified split `{}` |

## Blocking Items

- Gate 5 failed: current rule planner/refiner does not exceed the best baseline by the required margin.
- Gate 6 failed: verified-license subset is empty for the P5-H manifest.

## Decision

P5-H is not formally accepted unless every gate is PASS. P6 training remains blocked.
