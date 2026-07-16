# P5-H T1 Dataset Report

Manifest: `manifests/p5h_real_v1/manifest.json`
Content hash: `59deb3f0fa59b0232de57aa81fe84648896e15fb6b5b96d8ddebb6fc5d004240`

## Scale Gate

Target train/val/test: {'train': 300, 'val': 50, 'test': 50}
Actual splits: {'test': 50, 'train': 300, 'val': 50}
Samples before P4 score filter: 728
Samples after P4 score filter: 400
Min structure score: 0.7

## Score Distribution Before Split Cap

- p00: 0.6056
- p10: 0.6850
- p25: 0.7323
- p50: 0.7787
- p75: 0.8243
- p90: 0.8746
- p100: 0.9400

## License Counts In Kept Samples

- missing: 367
- unknown: 33

## Gate Result

- train: PASS (300 / 300)
- val: PASS (50 / 50)
- test: PASS (50 / 50)

Overall T1 scale gate: PASS
