# P6 Action Data Format

P6 deterministic pre-research exports macro-action trajectories as JSON and
token JSONL. P6 model training remains blocked until P5-HR paired preference
passes; this document only fixes the data interface.

Before any future P6 training command, run the release guard:

```bash
PYTHONPATH=. python3 -m cli.p6_release_guard \
  --gate reports/p5hr_gate_report.json \
  --out-json reports/p6_release_guard.json \
  --out-md reports/p6_release_guard.md
```

The guard must return exit code 0 before training is allowed. A non-zero exit
means the P5-HR report still blocks P6 training.

To summarize release status together with the deterministic P6 data path, run:

```bash
PYTHONPATH=. python3 -m cli.p6_readiness_report \
  --max-length 4096 \
  --out-json reports/p6_readiness_report.json \
  --out-md reports/p6_readiness_report.md
```

The readiness report can show the deterministic data path as ready while still
blocking training if the P5-HR release guard has not passed.

Before implementing or launching an action-transformer training run, execute the
training preflight:

```bash
PYTHONPATH=. python3 -m cli.p6_train_preflight \
  --tokens manifests/p6_trajectories/p5hr_verified_v1_compressed_tokens.jsonl \
  --max-length 4096 \
  --batch-size 4 \
  --out-json reports/p6_train_preflight.json \
  --out-md reports/p6_train_preflight.md
```

This command is intentionally non-training. It refuses to pass unless the P5-HR
release guard has passed and the deterministic token data is still valid.

The smoke training configuration is tracked at
`configs/example_p6_action_transformer_smoke.yaml`. Validate it with:

```bash
PYTHONPATH=. python3 -m cli.p6_validate_train_config \
  --config configs/example_p6_action_transformer_smoke.yaml \
  --out-json reports/p6_train_config_validation.json \
  --out-md reports/p6_train_config_validation.md
```

The validator is also non-training; it checks that the config matches the
current token data, length report, readiness report, and release guard.

The guarded launcher is available at `cli.p6_train_action_transformer`. While
P5-HR is blocked it writes a blocked report and exits non-zero:

```bash
PYTHONPATH=. python3 -m cli.p6_train_action_transformer \
  --tokens manifests/p6_trajectories/p5hr_verified_v1_compressed_tokens.jsonl \
  --max-length 4096 \
  --batch-size 4 \
  --preflight reports/p6_train_preflight.json \
  --out-json reports/p6_train_action_transformer_blocked.json \
  --out-md reports/p6_train_action_transformer_blocked.md
```

This launcher is a hard guard, not a training implementation. Actual P6 training
must still be implemented only after P5-HR is formally released.

To refresh every non-training status report after importing votes or changing
gate evidence, run:

```bash
PYTHONPATH=. python3 -m cli.refresh_status \
  --out-json reports/status_refresh.json \
  --out-md reports/status_refresh.md
```

This command treats expected blocked exits as successful refresh steps and then
writes `reports/status_snapshot.json/md`.

To pin deterministic P6 data and report artifacts before training, write the
artifact manifest:

```bash
PYTHONPATH=. python3 -m cli.p6_artifact_manifest \
  --out-json reports/p6_artifact_manifest.json \
  --out-md reports/p6_artifact_manifest.md
```

The manifest records SHA256 hashes and sizes for compressed tokens, trajectory
index, validation reports, config, preflight, and status snapshot.

## Source Trajectory

Each trajectory file is `actions.json`:

```json
{
  "schema_version": "litai.actions.v1",
  "actions": [
    {
      "type": "PLACE_FLOOR",
      "bounds": {"x0": 0, "x1": 3, "y0": 0, "y1": 0, "z0": 0, "z1": 3},
      "material": 1,
      "orientation": "z",
      "params": {}
    }
  ]
}
```

Actions replay through `actions.executor.ActionExecutor`. A valid P6 trajectory
must replay to the source block grid exactly, including block IDs.

## Token JSONL

Each line in `*_tokens.jsonl` is one trajectory:

```json
{
  "sample_id": "p5hr_proc_...",
  "source_action_path": "reports/p6_trajectories.../actions.json",
  "shape": [64, 64, 64],
  "length": 1234,
  "tokens": [
    {
      "type_id": 1,
      "x0": 0,
      "x1": 3,
      "y0": 0,
      "y1": 0,
      "z0": 0,
      "z1": 3,
      "material": 1,
      "orientation_id": 3
    }
  ]
}
```

Current vocab:

- `PLACE_WALL=0`
- `PLACE_FLOOR=1`
- `PLACE_ROOF=2`
- `PLACE_COLUMN=3`
- `CUT_OPENING=4`
- `PLACE_STAIRS=5`
- `PLACE_DETAIL=6`
- `REPLACE_REGION=7`
- `REMOVE_COMPONENT=8`
- `STOP=9`

Orientations:

- `none=0`
- `x=1`
- `y=2`
- `z=3`

## Current Artifacts

- Raw index: `manifests/p6_trajectories/p5hr_verified_v1_index.json`
- Raw tokens: `manifests/p6_trajectories/p5hr_verified_v1_tokens.jsonl`
- Compressed index: `manifests/p6_trajectories/p5hr_verified_v1_compressed_index.json`
- Compressed tokens: `manifests/p6_trajectories/p5hr_verified_v1_compressed_tokens.jsonl`

Use compressed tokens for future smoke training by default:

- raw mean length: `2415.30`
- compressed mean length: `1701.13`
- compressed token decode replay exact: PASS
- compressed max length: `3899`
- recommended smoke `max_length`: `4096` for full coverage; `2048` truncates about 28% of current sequences

## Validation Commands

```bash
PYTHONPATH=. python3 -m cli.p6_validate_token_dataset \
  --tokens manifests/p6_trajectories/p5hr_verified_v1_compressed_tokens.jsonl \
  --out-json reports/p6_token_dataset_validation_compressed.json \
  --out-md reports/p6_token_dataset_validation_compressed.md
```

```bash
PYTHONPATH=. python3 -m cli.p6_validate_trajectories \
  --trajectory-report manifests/p6_trajectories/p5hr_verified_v1_compressed_index.json \
  --out-json reports/p6_compressed_trajectory_validation_sample10.json \
  --out-md reports/p6_compressed_trajectory_validation_sample10.md \
  --sample-limit 10 \
  --step-stride 32
```

Dataset batching smoke:

```bash
PYTHONPATH=. python3 -m cli.p6_token_dataset_smoke \
  --tokens manifests/p6_trajectories/p5hr_verified_v1_compressed_tokens.jsonl \
  --out reports/p6_token_dataset_smoke.json \
  --limit 16 \
  --batch-size 4 \
  --max-length 4096
```

Length coverage:

```bash
PYTHONPATH=. python3 -m cli.p6_token_length_report \
  --tokens manifests/p6_trajectories/p5hr_verified_v1_compressed_tokens.jsonl \
  --out-json reports/p6_token_length_report.json \
  --out-md reports/p6_token_length_report.md
```

Replay/export smoke:

```bash
PYTHONPATH=. python3 -m cli.p6_replay_tokens \
  --tokens manifests/p6_trajectories/p5hr_verified_v1_compressed_tokens.jsonl \
  --out-dir reports/p6_token_replay_smoke \
  --report-json reports/p6_token_replay_report.json \
  --report-md reports/p6_token_replay_report.md \
  --limit 8
```

End-to-end deterministic smoke:

```bash
PYTHONPATH=. python3 -m cli.p6_deterministic_smoke \
  --manifest manifests/p5hr_verified_v1/manifest.json \
  --work-dir reports/p6_deterministic_smoke \
  --split test \
  --limit 8 \
  --batch-size 4 \
  --max-length 4096 \
  --report-json reports/p6_deterministic_smoke_report.json \
  --report-md reports/p6_deterministic_smoke_report.md
```

## Known Risk

Temporary scaffold supports still dominate the token stream. Compression reduces
length by about 30%, but `PLACE_COLUMN` remains the largest token class. Before
full action Transformer training, either add a scaffold macro action or merge
support columns more aggressively while preserving replay exactness and
intermediate-state checks.
