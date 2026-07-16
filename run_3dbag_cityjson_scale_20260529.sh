#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/ubuntu/mc_build_data}"
REPO="${REPO:-/home/ubuntu/litai}"
PY="${PY:-python3}"
REPORT_DIR="$ROOT/reports/dataset_hunt_20260529"
EXTERNAL="$ROOT/external/3dbag_cityjson_scale_20260529"
FEATURES="$EXTERNAL/features.jsonl"
SEEN_IDS="$EXTERNAL/seen_ids.txt"
DONE_BBOXES="$EXTERNAL/done_bboxes.txt"
FAILED_BBOXES="$EXTERNAL/failed_bboxes.txt"
PRE="$ROOT/preprocessed/3dbag_cityjson_scale_20260529_v1"
PATCH="$ROOT/exports/patch64_3dbag_cityjson_scale_20260529_v1"
PATCH_FILTERED="$ROOT/exports/patch64_3dbag_cityjson_scale_20260529_geomfilter_v1"
PREVIEW="$REPORT_DIR/previews/3dbag_cityjson_scale_20260529"

mkdir -p "$EXTERNAL" "$REPORT_DIR" "$PREVIEW"

log() {
  printf '[%s] %s\n' "$(date '+%F %T %Z')" "$*"
}

fetch_bbox() {
  local bbox="$1"
  local tmp="$EXTERNAL/tmp_${bbox//,/ _}.jsonl"
  tmp="${tmp// /_}"
  local status=0
  set +e
  "$PY" "$REPO/fetch_3dbag_cityjson_20260529.py" \
    --bbox "$bbox" \
    --output-jsonl "$tmp" \
    --page-limit "${PAGE_LIMIT:-100}" \
    --max-pages "${MAX_PAGES_PER_BBOX:-20}" \
    --max-features "${MAX_FEATURES_PER_BBOX:-1000}" \
    --sleep "${FETCH_SLEEP:-1.0}" \
    --retries "${FETCH_RETRIES:-6}" \
    --retry-sleep "${FETCH_RETRY_SLEEP:-8.0}"
  status=$?
  set -e
  if [ ! -s "$tmp" ]; then
    log "bbox $bbox produced no feature file; status=$status"
    printf '%s\tstatus=%s\tno_features\n' "$bbox" "$status" >> "$FAILED_BBOXES"
    return 0
  fi
  "$PY" - "$tmp" "$FEATURES" "$SEEN_IDS" <<'PY'
import json
import sys
from pathlib import Path

tmp = Path(sys.argv[1])
features = Path(sys.argv[2])
seen_path = Path(sys.argv[3])
seen = set()
if seen_path.exists():
    seen = {line.strip() for line in seen_path.read_text(encoding="utf-8").splitlines() if line.strip()}
added = 0
features.parent.mkdir(parents=True, exist_ok=True)
with open(features, "a", encoding="utf-8") as out:
    for line in tmp.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        fid = str(row.get("id") or "")
        if not fid or fid in seen:
            continue
        out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        seen.add(fid)
        added += 1
seen_path.write_text("\n".join(sorted(seen)) + ("\n" if seen else ""), encoding="utf-8")
print(json.dumps({"tmp": str(tmp), "added": added, "seen": len(seen)}, ensure_ascii=False, sort_keys=True))
PY
  rm -f "$tmp"
  if [ "$status" -eq 0 ]; then
    if ! grep -Fxq "$bbox" "$DONE_BBOXES" 2>/dev/null; then
      printf '%s\n' "$bbox" >> "$DONE_BBOXES"
    fi
  else
    log "bbox $bbox fetch failed after retries; kept partial data and will skip this bbox"
    printf '%s\tstatus=%s\tpartial_kept\n' "$bbox" "$status" >> "$FAILED_BBOXES"
    if ! grep -Fxq "$bbox" "$DONE_BBOXES" 2>/dev/null; then
      printf '%s\n' "$bbox" >> "$DONE_BBOXES"
    fi
  fi
}

fetch_grid() {
  log "fetch 3DBAG CityJSON scale grid"
  if [ "${RESUME_FETCH:-0}" != "1" ]; then
    : > "$FEATURES"
    : > "$SEEN_IDS"
    : > "$DONE_BBOXES"
    : > "$FAILED_BBOXES"
  elif [ -s "$FEATURES" ] && [ ! -s "$SEEN_IDS" ]; then
    "$PY" - "$FEATURES" "$SEEN_IDS" <<'PY'
import json
import sys
from pathlib import Path
features = Path(sys.argv[1])
seen_path = Path(sys.argv[2])
seen = []
for line in features.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    fid = str(row.get("id") or "")
    if fid:
        seen.append(fid)
seen_path.write_text("\n".join(sorted(set(seen))) + ("\n" if seen else ""), encoding="utf-8")
print(json.dumps({"rebuilt_seen": len(set(seen))}, sort_keys=True))
PY
  fi
  touch "$DONE_BBOXES"
  touch "$FAILED_BBOXES"
  local step="${GRID_STEP:-1000}"
  local x0="${GRID_X0:-118000}"
  local y0="${GRID_Y0:-482000}"
  local nx="${GRID_NX:-5}"
  local ny="${GRID_NY:-5}"
  local max_total="${MAX_TOTAL_FEATURES:-6000}"
  local ix iy minx miny maxx maxy total
  for ((iy=0; iy<ny; iy++)); do
    for ((ix=0; ix<nx; ix++)); do
      minx=$((x0 + ix * step))
      miny=$((y0 + iy * step))
      maxx=$((minx + step))
      maxy=$((miny + step))
      bbox="${minx},${miny},${maxx},${maxy}"
      if [ "${RESUME_FETCH:-0}" = "1" ] && grep -Fxq "$bbox" "$DONE_BBOXES" 2>/dev/null; then
        log "skip completed bbox $bbox"
        continue
      fi
      total=$(wc -l < "$FEATURES" | tr -d ' ' || true)
      if [ "$max_total" -gt 0 ] && [ "${total:-0}" -ge "$max_total" ]; then
        return 0
      fi
      log "fetch bbox $bbox"
      fetch_bbox "$bbox"
      total=$(wc -l < "$FEATURES" | tr -d ' ')
      log "features total=$total"
      if [ "$max_total" -gt 0 ] && [ "$total" -ge "$max_total" ]; then
        return 0
      fi
    done
  done
}

import_cityjson() {
  log "import CityJSON features to canonical sparse 64^3"
  rm -rf "$PRE"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.import_cityjson_buildings \
    --input "$FEATURES" \
    --output-dir "$PRE" \
    --source-name 3dbag_cityjson_scale_20260529 \
    --source-url "https://api.3dbag.nl/collections/pand/items" \
    --source-license "CC-BY-4.0" \
    --target-accepted "${TARGET_ACCEPTED:-5000}" \
    --sample-spacing "${SAMPLE_SPACING:-0.75}" \
    --thickness "${THICKNESS:-1}" \
    --min-real-footprint-m "${MIN_REAL_FOOTPRINT_M:-4.0}" \
    --min-real-height-m "${MIN_REAL_HEIGHT_M:-2.8}" \
    --progress-every 500
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.validate "$PRE"
}

export_patches() {
  log "export patches"
  rm -rf "$PATCH"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.export_patches \
    --dataset-dir "$PRE" \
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
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.validate_patches "$PATCH_FILTERED" --workers "${WORKERS:-10}"
}

preview() {
  log "render previews"
  rm -rf "$PREVIEW"
  mkdir -p "$PREVIEW"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.preview "$PRE" \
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
  log "summarize"
  "$PY" - "$FEATURES" "$PRE" "$PATCH" "$PATCH_FILTERED" "$REPORT_DIR/3dbag_cityjson_scale_20260529_summary.json" <<'PY'
import json
import sys
from pathlib import Path

features = Path(sys.argv[1])
pre = Path(sys.argv[2])
patch = Path(sys.argv[3])
filtered = Path(sys.argv[4])
out = Path(sys.argv[5])

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"missing": True, "path": str(path)}

payload = {
    "features_jsonl": str(features),
    "feature_lines": sum(1 for _ in features.open("r", encoding="utf-8")) if features.exists() else 0,
    "preprocessed_summary": read_json(pre / "reports/summary.json"),
    "preprocessed_validation": read_json(pre / "reports/validation.json"),
    "patch_summary": read_json(patch / "reports/summary.json"),
    "patch_validation": read_json(patch / "reports/export_validation.json"),
    "filtered_patch_summary": read_json(filtered / "reports/summary.json"),
    "filtered_patch_validation": read_json(filtered / "reports/export_validation.json"),
}
out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
PY
}

case "${1:-all}" in
  fetch) fetch_grid ;;
  import) import_cityjson ;;
  export) export_patches ;;
  filter) filter_patches ;;
  preview) preview ;;
  summarize) summarize ;;
  all)
    fetch_grid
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
