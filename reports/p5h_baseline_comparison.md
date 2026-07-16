# P5-H Baseline Comparison

- Manifest: `manifests/p5h_real_v1/manifest.json`
- Count: `50`
- Delta threshold: `0.064689`
- Gate 5: `FAIL`

| Variant | Count | Mean S | Std | Min | Max |
|---|---:|---:|---:|---:|---:|
| target_test | 50 | 0.827381 | 0.064689 | 0.714537 | 0.940000 |
| ours_rule_planner_refiner | 50 | 0.928862 | 0.003422 | 0.922273 | 0.934560 |
| proc_complete_box | 50 | 0.919515 | 0.000000 | 0.919515 | 0.919515 |
| proc_missing_roof_box | 50 | 0.848000 | 0.000000 | 0.848000 | 0.848000 |
| repo_history_pool | 50 | 0.603995 | 0.061189 | 0.447437 | 0.779067 |

## Gate 5

- ours_mean: `0.928862`
- best_baseline_mean: `0.919515`
- lead: `0.009347`
- required lead: `>0.064689`

## Repo Baseline Status

- repo_pool: loaded `remote_artifacts/v100/structure_continuous_multiseed_mixed_selected_20260529/2_5_multiseed_fast/selected/samples.npz` and `remote_artifacts/v100/structure_continuous_multiseed_mixed_selected_20260529/5_10_multiseed_fast/selected/samples.npz`
- repo_torch: not run in T4 comparison; historical generated pool used as repo baseline to avoid CPU-heavy service inference
