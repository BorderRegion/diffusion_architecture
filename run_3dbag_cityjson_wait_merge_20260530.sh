#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/ubuntu/mc_build_data}"
REPO="${REPO:-/home/ubuntu/litai}"
RUN_ID="${RUN_ID:-dataset_hunt_20260529}"
WAIT_SECONDS="${WAIT_SECONDS:-300}"
MIN_FREE_GB="${MIN_FREE_GB:-35}"
WORKERS="${WORKERS:-10}"
MERGE_NAME="${MERGE_NAME:-3dbag_cityjson_19_batch_merged_20260530}"

REPORT_DIR="$ROOT/reports/$RUN_ID"
LOG="$ROOT/logs/${MERGE_NAME}_wait_merge.log"
PID="$ROOT/jobs/${MERGE_NAME}_wait_merge.pid"

COMPLETED_BATCHES=(
  3dbag_cityjson_scale_20260529
  3dbag_cityjson_rotterdam_20260529
  3dbag_cityjson_utrecht_20260530
  3dbag_cityjson_eindhoven_20260530
)

ACTIVE_BATCHES=(
  3dbag_cityjson_groningen_20260530
  3dbag_cityjson_maastricht_20260530
  3dbag_cityjson_haarlem_20260530
  3dbag_cityjson_arnhem_20260530
  3dbag_cityjson_enschede_20260530
  3dbag_cityjson_tilburg_20260530
  3dbag_cityjson_leiden_20260530
  3dbag_cityjson_zwolle_20260530
  3dbag_cityjson_leeuwarden_20260530
  3dbag_cityjson_breda_20260530
  3dbag_cityjson_apeldoorn_20260530
  3dbag_cityjson_alkmaar_20260530
  3dbag_cityjson_s_hertogenbosch_20260530
  3dbag_cityjson_amersfoort_20260530
  3dbag_cityjson_zaanstad_20260530
)

mkdir -p "$ROOT/logs" "$ROOT/jobs" "$REPORT_DIR"

log() {
  printf '[%s] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"
}

free_gb() {
  df -BG / | awk 'NR==2{gsub(/G/,"",$4); print $4}'
}

summary_path() {
  printf '%s/%s_summary.json' "$REPORT_DIR" "$1"
}

preprocessed_path() {
  printf '%s/preprocessed/%s_v1' "$ROOT" "$1"
}

check_disk() {
  local free
  free="$(free_gb)"
  log "free_disk_gb=$free min_required_gb=$MIN_FREE_GB"
  if [ "$free" -lt "$MIN_FREE_GB" ]; then
    log "not enough disk for safe merge; exiting without deletion"
    exit 1
  fi
}

wait_for_batches() {
  local missing batch summary pre
  while true; do
    missing=0
    for batch in "${COMPLETED_BATCHES[@]}" "${ACTIVE_BATCHES[@]}"; do
      summary="$(summary_path "$batch")"
      pre="$(preprocessed_path "$batch")"
      if [ ! -s "$summary" ] || [ ! -d "$pre" ]; then
        missing=$((missing + 1))
      fi
    done
    log "missing_batch_outputs=$missing"
    if [ "$missing" -eq 0 ]; then
      return 0
    fi
    sleep "$WAIT_SECONDS"
  done
}

run_merge() {
  local inputs=()
  local batch
  for batch in "${COMPLETED_BATCHES[@]}" "${ACTIVE_BATCHES[@]}"; do
    inputs+=("$(preprocessed_path "$batch")")
  done
  check_disk
  log "start merge $MERGE_NAME inputs=${#inputs[@]}"
  WORKERS="$WORKERS" MERGE_NAME="$MERGE_NAME" bash "$REPO/run_3dbag_cityjson_merge_20260529.sh" "${inputs[@]}"
  log "merge done $MERGE_NAME"
}

main() {
  if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null && [ "${ALLOW_ALREADY_RUNNING:-0}" != "1" ]; then
    log "already running pid=$(cat "$PID")"
    exit 0
  fi
  echo "$$" > "$PID"
  trap 'rm -f "$PID"' EXIT
  bash -n "$REPO/run_3dbag_cityjson_merge_20260529.sh"
  check_disk
  wait_for_batches
  run_merge
}

main "$@"
