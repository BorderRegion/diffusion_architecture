# P5-H License Triage

- Ledger rows: `774`
- Ledger class counts: `{'unverified': 772, 'verified': 2}`
- Manifest: `manifests/p5h_real_v1/manifest.json`
- Manifest samples: `400`
- Manifest license class counts: `{'unverified': 400}`
- Manifest split by license class: `{'test': {'unverified': 50}, 'train': {'unverified': 300}, 'val': {'unverified': 50}}`

## Verified-Only Gate

- Required train/val/test: `{'train': 300, 'val': 50, 'test': 50}`
- Verified train/val/test: `{}`
- Gate 6: `FAIL`

## Conclusion

The current P5-H manifest is license-conditional. It has no verified samples in the formal train/val/test split.
P6 training must remain blocked until a verified-license subset is imported or the dataset licenses are resolved by source-level evidence.

## Class Rules

- verified: explicit non-empty license string present in source metadata
- unverified: missing/unknown/null license metadata
- excluded: explicit incompatible marker such as all-rights-reserved, non-commercial, no-derivatives, or proprietary
