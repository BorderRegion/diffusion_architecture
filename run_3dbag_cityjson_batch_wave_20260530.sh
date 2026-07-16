#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/ubuntu/mc_build_data}"
REPO="${REPO:-/home/ubuntu/litai}"
FETCH_SLEEP="${FETCH_SLEEP:-1.25}"
MAX_TOTAL_FEATURES="${MAX_TOTAL_FEATURES:-8500}"
TARGET_ACCEPTED="${TARGET_ACCEPTED:-6000}"
MAX_PAGES_PER_BBOX="${MAX_PAGES_PER_BBOX:-25}"
WORKERS="${WORKERS:-10}"

mkdir -p "$ROOT/logs" "$ROOT/jobs"
bash -n "$REPO/run_3dbag_cityjson_batch_20260529.sh"

start_batch() {
  local name="$1"
  local x0="$2"
  local y0="$3"
  local pidfile="$ROOT/jobs/$name.pid"
  local log="$ROOT/logs/$name.log"
  if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "$name already_running pid=$(cat "$pidfile")"
    return 0
  fi
  BATCH_NAME="$name" \
  GRID_X0="$x0" GRID_Y0="$y0" GRID_NX=6 GRID_NY=6 GRID_STEP=1000 \
  MAX_TOTAL_FEATURES="$MAX_TOTAL_FEATURES" TARGET_ACCEPTED="$TARGET_ACCEPTED" \
  FETCH_SLEEP="$FETCH_SLEEP" FETCH_RETRY_SLEEP=10 MAX_PAGES_PER_BBOX="$MAX_PAGES_PER_BBOX" \
  WORKERS="$WORKERS" \
  nohup bash "$REPO/run_3dbag_cityjson_batch_20260529.sh" all > "$log" 2>&1 &
  echo $! > "$pidfile"
  echo "$name started pid=$(cat "$pidfile") log=$log"
}

case "${1:-wave2}" in
  wave2)
    start_batch 3dbag_cityjson_groningen_20260530 232000 581000
    start_batch 3dbag_cityjson_maastricht_20260530 175000 315000
    start_batch 3dbag_cityjson_haarlem_20260530 101000 486000
    ;;
  wave3)
    start_batch 3dbag_cityjson_arnhem_20260530 188000 442000
    start_batch 3dbag_cityjson_enschede_20260530 255000 470000
    start_batch 3dbag_cityjson_tilburg_20260530 130000 395000
    ;;
  wave4)
    start_batch 3dbag_cityjson_leiden_20260530 91000 462000
    start_batch 3dbag_cityjson_zwolle_20260530 200000 501000
    start_batch 3dbag_cityjson_leeuwarden_20260530 178000 578000
    ;;
  wave5)
    start_batch 3dbag_cityjson_breda_20260530 108000 397000
    start_batch 3dbag_cityjson_apeldoorn_20260530 190000 466000
    start_batch 3dbag_cityjson_alkmaar_20260530 109000 515000
    ;;
  wave6)
    start_batch 3dbag_cityjson_s_hertogenbosch_20260530 146000 408000
    start_batch 3dbag_cityjson_amersfoort_20260530 151000 461000
    start_batch 3dbag_cityjson_zaanstad_20260530 112000 493000
    ;;
  wave7)
    start_batch 3dbag_cityjson_dordrecht_20260530 104000 423000
    start_batch 3dbag_cityjson_nijmegen_20260530 184000 426000
    start_batch 3dbag_cityjson_hilversum_20260530 139000 470000
    ;;
  *)
    echo "usage: $0 {wave2|wave3|wave4|wave5|wave6|wave7}" >&2
    exit 2
    ;;
esac
