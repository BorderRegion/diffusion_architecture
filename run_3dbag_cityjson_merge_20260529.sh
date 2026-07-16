#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/ubuntu/mc_build_data}"
REPO="${REPO:-/home/ubuntu/litai}"
PY="${PY:-python3}"
REPORT_DIR="$ROOT/reports/dataset_hunt_20260529"
MERGE_NAME="${MERGE_NAME:-3dbag_cityjson_merged_20260529}"
MERGED="$ROOT/preprocessed/${MERGE_NAME}_v1"
PATCH="$ROOT/exports/patch64_${MERGE_NAME}_v1"
PATCH_FILTERED="$ROOT/exports/patch64_${MERGE_NAME}_geomfilter_v1"
PREVIEW="$REPORT_DIR/previews/$MERGE_NAME"
SUMMARY="$REPORT_DIR/${MERGE_NAME}_summary.json"

if [ "$#" -lt 1 ]; then
  echo "usage: $0 /path/to/preprocessed_batch1 [name=/path/to/preprocessed_batch2 ...]" >&2
  exit 2
fi

log() {
  printf '[%s] %s\n' "$(date '+%F %T %Z')" "$*"
}

merge_inputs() {
  local input_args=()
  local item
  for item in "$@"; do
    input_args+=(--input "$item")
  done
  log "merge canonical CityJSON batches into $MERGED"
  rm -rf "$MERGED"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.merge_canonical_datasets \
    "${input_args[@]}" \
    --output-dir "$MERGED" \
    --dedupe occupancy_hash \
    --link-mode auto
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.validate "$MERGED"
}

export_patches() {
  log "export merged patches"
  rm -rf "$PATCH"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.export_patches \
    --dataset-dir "$MERGED" \
    --output-dir "$PATCH" \
    --patch-size 64 \
    --workers "${WORKERS:-10}" \
    --include-label building \
    --patches-per-large 1 \
    --large-crop-strategy body_grid \
    --min-fill "${MIN_FILL:-0.004}" \
    --min-patch-non-air "${MIN_PATCH_NON_AIR:-768}" \
    --dedupe occupancy
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.validate_patches "$PATCH" --workers "${WORKERS:-10}"
}

filter_patches() {
  log "filter merged patch geometry"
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
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.validate_patches "$PATCH_FILTERED" --workers "${WORKERS:-10}"
}

preview() {
  log "render merged previews"
  rm -rf "$PREVIEW"
  mkdir -p "$PREVIEW"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.preview "$MERGED" \
    --count 48 \
    --preview-dir "$PREVIEW/source" \
    --panel 280 \
    --max-points 180000
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.preview_patches "$PATCH_FILTERED" \
    --count 48 \
    --preview-dir "$PREVIEW/patches" \
    --panel 280 \
    --max-points 180000
}

summarize() {
  log "summarize merged CityJSON export"
  "$PY" - "$MERGED" "$PATCH" "$PATCH_FILTERED" "$SUMMARY" <<'PY'
import json
import sys
from pathlib import Path

merged = Path(sys.argv[1])
patch = Path(sys.argv[2])
filtered = Path(sys.argv[3])
out = Path(sys.argv[4])

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"missing": True, "path": str(path)}

payload = {
    "merged_preprocessed": str(merged),
    "preprocessed_summary": read_json(merged / "reports/summary.json"),
    "preprocessed_validation": read_json(merged / "reports/validation.json"),
    "patch_summary": read_json(patch / "reports/summary.json"),
    "patch_validation": read_json(patch / "reports/export_validation.json"),
    "filtered_patch_summary": read_json(filtered / "reports/summary.json"),
    "filtered_patch_validation": read_json(filtered / "reports/export_validation.json"),
}
out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
PY
}

merge_inputs "$@"
export_patches
filter_patches
preview
summarize
