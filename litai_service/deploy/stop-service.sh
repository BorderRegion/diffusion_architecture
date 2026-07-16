#!/usr/bin/env bash
set -euo pipefail

BASE="${LITAI_BASE:-$HOME/litai-generator}"
PIDFILE="$BASE/litai-service.pid"

if [ ! -f "$PIDFILE" ]; then
  exit 0
fi

pid="$(cat "$PIDFILE" 2>/dev/null || true)"
if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
  rm -f "$PIDFILE"
  exit 0
fi

kill "$pid" 2>/dev/null || true
for _ in $(seq 1 20); do
  if ! kill -0 "$pid" 2>/dev/null; then
    rm -f "$PIDFILE"
    exit 0
  fi
  sleep 1
done

kill -9 "$pid" 2>/dev/null || true
rm -f "$PIDFILE"
