#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/ubuntu/mc_build_data}"
REPO="${REPO:-/home/ubuntu/litai}"
PY="${PY:-python3}"
REPORT_DIR="$ROOT/reports/dataset_hunt_20260529"
EXTERNAL="$ROOT/external/3dbag_cityjson_pilot_20260529"
FEATURES="$EXTERNAL/features.jsonl"
PRE="$ROOT/preprocessed/3dbag_cityjson_pilot_20260529_v1"
PATCH="$ROOT/exports/patch64_3dbag_cityjson_pilot_20260529_v1"
PATCH_FILTERED="$ROOT/exports/patch64_3dbag_cityjson_pilot_20260529_geomfilter_v1"
PREVIEW="$REPORT_DIR/previews/3dbag_cityjson_pilot_20260529"

mkdir -p "$EXTERNAL" "$REPORT_DIR" "$PREVIEW"

log() {
  printf '[%s] %s\n' "$(date '+%F %T %Z')" "$*"
}

fetch() {
  log "fetch 3DBAG CityJSON features"
  # A small Amsterdam-area RD bbox. Keep this intentionally limited and slow.
  "$PY" "$REPO/fetch_3dbag_cityjson_20260529.py" \
    --bbox "${BBOX:-118000,482000,119000,483000}" \
    --output-jsonl "$FEATURES" \
    --page-limit "${PAGE_LIMIT:-100}" \
    --max-pages "${MAX_PAGES:-12}" \
    --max-features "${MAX_FEATURES:-1200}" \
    --sleep "${FETCH_SLEEP:-1.2}"
}

import_cityjson() {
  log "import CityJSON features to canonical sparse 64^3"
  rm -rf "$PRE"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.import_cityjson_buildings \
    --input "$FEATURES" \
    --output-dir "$PRE" \
    --source-name 3dbag_cityjson_pilot_20260529 \
    --source-url "https://api.3dbag.nl/collections/pand/items" \
    --source-license "CC-BY-4.0" \
    --target-accepted "${TARGET_ACCEPTED:-1000}" \
    --sample-spacing "${SAMPLE_SPACING:-0.75}" \
    --thickness "${THICKNESS:-1}" \
    --min-real-footprint-m "${MIN_REAL_FOOTPRINT_M:-4.0}" \
    --min-real-height-m "${MIN_REAL_HEIGHT_M:-2.8}" \
    --progress-every 100
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.validate "$PRE"
}

export_patches() {
  log "export 3DBAG patches"
  rm -rf "$PATCH"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.export_patches \
    --dataset-dir "$PRE" \
    --output-dir "$PATCH" \
    --patch-size 64 \
    --workers "${WORKERS:-8}" \
    --include-label building \
    --patches-per-large 1 \
    --large-crop-strategy body_grid \
    --min-fill "${MIN_FILL:-0.004}" \
    --min-patch-non-air "${MIN_PATCH_NON_AIR:-768}" \
    --dedupe occupancy
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.validate_patches "$PATCH" --workers "${WORKERS:-8}"
}

filter_patches() {
  log "filter patch geometry"
  rm -rf "$PATCH_FILTERED"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.filter_patch_export_geometry "$PATCH" \
    --output-dir "$PATCH_FILTERED" \
    --include-label building \
    --min-patch-non-air "${FILTER_MIN_PATCH_NON_AIR:-768}" \
    --min-bbox-min-dim "${FILTER_MIN_BBOX_MIN_DIM:-5}" \
    --min-horizontal-min-dim "${FILTER_MIN_HORIZONTAL_MIN_DIM:-7}" \
    --min-height "${FILTER_MIN_HEIGHT:-6}" \
    --max-axis-slice-ratio "${FILTER_MAX_AXIS_SLICE_RATIO:-0.50}" \
    --dedupe occupancy
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.validate_patches "$PATCH_FILTERED" --workers "${WORKERS:-8}"
}

preview() {
  log "render previews"
  rm -rf "$PREVIEW"
  mkdir -p "$PREVIEW"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.preview "$PRE" \
    --count 36 \
    --preview-dir "$PREVIEW/source" \
    --panel 280 \
    --max-points 180000
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.preview_patches "$PATCH_FILTERED" \
    --count 36 \
    --preview-dir "$PREVIEW/patches" \
    --panel 280 \
    --max-points 180000
}

summarize() {
  log "summarize"
  {
    printf '{\n'
    printf '  "features_jsonl": %s,\n' "$(printf '%s' "$FEATURES" | "$PY" -c 'import json,sys; print(json.dumps(sys.stdin.read()))')"
    printf '  "preprocessed_summary": '
    cat "$PRE/reports/summary.json"
    printf ',\n  "patch_summary": '
    cat "$PATCH/reports/summary.json"
    printf ',\n  "filtered_patch_summary": '
    cat "$PATCH_FILTERED/reports/summary.json"
    printf '\n}\n'
  } > "$REPORT_DIR/3dbag_cityjson_pilot_20260529_summary.json"
  cat "$REPORT_DIR/3dbag_cityjson_pilot_20260529_summary.json"
}

case "${1:-all}" in
  fetch) fetch ;;
  import) import_cityjson ;;
  export) export_patches ;;
  filter) filter_patches ;;
  preview) preview ;;
  summarize) summarize ;;
  all)
    fetch
    import_cityjson
    export_patches
    filter_patches
    preview
    summarize
    ;;
  *)
    echo "usage: $0 {all|fetch|import|export|filter|preview|summarize}" >&2
    exit 2
    ;;
esac
