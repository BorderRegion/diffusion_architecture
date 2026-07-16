#!/usr/bin/env bash
set -euo pipefail

BASE="${LITAI_BASE:-$HOME/litai-generator}"
PIDFILE="$BASE/litai-service.pid"
LOG_DIR="$BASE/logs"
LOG_FILE="$LOG_DIR/service.log"

mkdir -p "$LOG_DIR"

if [ -f "$PIDFILE" ]; then
  pid="$(cat "$PIDFILE" 2>/dev/null || true)"
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    exit 0
  fi
  rm -f "$PIDFILE"
fi

nohup "$BASE/start-service.sh" >> "$LOG_FILE" 2>&1 &
echo "$!" > "$PIDFILE"
