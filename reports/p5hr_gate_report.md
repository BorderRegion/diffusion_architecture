# P5-HR Gate Report

- Overall: `FAIL`
- P6 training release: `FAIL`

| Gate | Status | Evidence |
|---|---|---|
| G1 dataset scale/no leakage | PASS | verified splits {'test': 63, 'train': 375, 'val': 62}; exact dup 0; near dup 0 |
| G2 end-to-end export | PASS | carried from P5-H: round-trip True, score 0.9282979645294389 |
| G3 overlap tiling/seam | PASS | carried from P5-H seam {'internal_roof_continuity': 1.0, 'internal_wall_continuity': 1.0, 'passes': True, 'roof_delta': 0.0, 'seam_roof_continuity': 1.0, 'seam_wall_continuity': 1.0, 'wall_delta': 0.0} |
| G4' stability thresholds | PASS | pass ratio 1.0 over 32 seeds |
| G5' automatic multidimensional baseline | PASS | learning smoke planner/refiner True/True; ours variant ours_learning; multidim pass True; fidelity lead 0.04575893920951757; generated report reports/p5hr_learning_generator_plot_report.json |
| G5' paired preference | FAIL | preference recorded True; pass False |
| G6 verified license | PASS | verified license split counts {'test': {'verified': 63}, 'train': {'verified': 375}, 'val': {'verified': 62}} |

## Blocking Items

- G5' paired preference: paired human preference votes are missing or below threshold

## Decision

P5-HR is not formally accepted until every gate is PASS. The automatic G5' multidimensional checks now have a learning end-to-end generator path, but paired preference evidence is still required. P6 training remains blocked; only deterministic P6 pre-research may continue.

## Artifacts

- p5h_gate: `reports/p5h_gate_report.json`
- verified_dataset: `reports/p5hr_dataset_report.json`
- dedup_scan: `reports/p5hr_dedup_scan.json`
- stability: `reports/p5hr_stability.json`
- multidim_eval: `reports/p5hr_multidim_eval_learning_plot.json`
- learning_generate: `reports/p5hr_learning_generator_plot_report.json`
- learning_evidence: `reports/p5hr_learning_model_evidence.json`
- preference: `reports/p5hr_pref_eval.json`
