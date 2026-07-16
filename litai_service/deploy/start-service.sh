#!/usr/bin/env bash
set -euo pipefail

BASE="${LITAI_BASE:-$HOME/litai-generator}"
RELEASE="${LITAI_RELEASE:-$BASE/current}"
PYTHON="${LITAI_PYTHON:-$BASE/torch-env/bin/python}"

HOST="${LITAI_HOST:-127.0.0.1}"
PORT="${LITAI_PORT:-8765}"
THREADS="${LITAI_TORCH_THREADS:-1}"
STEPS="${LITAI_SAMPLE_STEPS:-20}"
CANDIDATES="${LITAI_CANDIDATE_COUNT:-1}"
NICE_LEVEL="${LITAI_NICE:-15}"

if [ ! -x "$PYTHON" ]; then
  echo "LitAI python not found: $PYTHON" >&2
  exit 1
fi

cd "$RELEASE"
export PYTHONPATH="$RELEASE"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

exec nice -n "$NICE_LEVEL" "$PYTHON" litai_service/litai_service.py \
  --host "$HOST" \
  --port "$PORT" \
  --small-pool-json "$RELEASE/litai_service/pools/small.json.gz" \
  --large-pool-json "$RELEASE/litai_service/pools/large.json.gz" \
  --enable-torch \
  --model-dir "$RELEASE/litai_service/model" \
  --torch-threads "$THREADS" \
  --sample-steps "$STEPS" \
  --candidate-count "$CANDIDATES"
