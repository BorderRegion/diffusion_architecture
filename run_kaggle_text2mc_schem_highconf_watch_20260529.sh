#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/home/ubuntu/litai}"
ROOT="${ROOT:-/home/ubuntu/mc_build_data}"
PY="${PY:-$ROOT/venvs/parquet_probe/bin/python}"
WORKERS="${WORKERS:-12}"
RUN_ID="${RUN_ID:-dataset_hunt_20260529}"

PRE="$ROOT/preprocessed/kaggle_text2mc_20260529_v1"
AUD="$ROOT/audits/kaggle_text2mc_20260529_v1_p64"
EXP="$ROOT/exports/patch64_kaggle_text2mc_schem_highconf_20260529_v1"
REPORT_DIR="$ROOT/reports/$RUN_ID"
SUMMARY="$REPORT_DIR/kaggle_text2mc_schem_highconf_summary_20260529.json"
LOG="$ROOT/logs/kaggle_text2mc_schem_highconf_watch_20260529.log"
LOCK="$ROOT/jobs/kaggle_text2mc_schem_highconf_watch_20260529.lock"

mkdir -p "$REPORT_DIR" "$(dirname "$LOG")" "$(dirname "$LOCK")"

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$LOG"
}

ensure_runtime() {
  if [ ! -x "$PY" ]; then
    PY=python3
  fi
  "$PY" - <<'PY' >/dev/null 2>&1 || "$PY" -m pip install --quiet pillow
import PIL
PY
}

wait_for_audit() {
  log "wait for shauncomino/Text2MC schematic audit"
  while true; do
    if [ -s "$AUD/source_manifest.jsonl" ] && [ -s "$AUD/reports/summary.json" ] && [ -d "$PRE/samples" ]; then
      break
    fi
    sleep "${WAIT_SECONDS:-300}"
  done
  log "schematic audit ready"
}

export_highconf() {
  ensure_runtime
  if [ -f "$EXP/reports/export_validation.json" ]; then
    log "schematic high-confidence export already exists: $EXP"
    return 0
  fi
  log "export high-confidence shauncomino/Text2MC schematic patches"
  rm -rf "$EXP"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.export_patches \
    --dataset-dir "$PRE" \
    --source-manifest "$AUD/source_manifest.jsonl" \
    --output-dir "$EXP" \
    --patch-size 64 \
    --workers "$WORKERS" \
    --include-label building \
    --exclude-label redstone \
    --exclude-label sculpture \
    --exclude-label vehicle \
    --exclude-label natural \
    --exclude-label tree_or_vegetation \
    --exclude-label pixel_art \
    --exclude-label flat_art_or_map \
    --include-body-tier strict \
    --min-body-score "${KAGGLE_TEXT2MC_SCHEM_HC_MIN_BODY_SCORE:-80}" \
    --max-source-max-dim "${KAGGLE_TEXT2MC_SCHEM_HC_MAX_SOURCE_DIM:-512}" \
    --patches-per-large "${KAGGLE_TEXT2MC_SCHEM_HC_PATCHES_PER_LARGE:-1}" \
    --large-crop-strategy body_grid \
    --min-fill "${KAGGLE_TEXT2MC_SCHEM_HC_MIN_FILL:-0.004}" \
    --min-patch-non-air "${KAGGLE_TEXT2MC_SCHEM_HC_MIN_PATCH_NON_AIR:-768}" \
    --dedupe block
  log "validate high-confidence shauncomino/Text2MC schematic patches"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.validate_patches "$EXP" --workers "$WORKERS"
  log "render high-confidence shauncomino/Text2MC schematic preview"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.preview_patches "$EXP" --count 36 --seed 20260529 --panel 280
}

summarize() {
  ensure_runtime
  ROOT="$ROOT" SUMMARY="$SUMMARY" "$PY" - <<'PY'
from pathlib import Path
import json
import os

root = Path(os.environ["ROOT"])
paths = {
    "import": root / "preprocessed" / "kaggle_text2mc_20260529_v1" / "reports" / "summary.json",
    "audit": root / "audits" / "kaggle_text2mc_20260529_v1_p64" / "reports" / "summary.json",
    "highconf_export": root / "exports" / "patch64_kaggle_text2mc_schem_highconf_20260529_v1" / "reports" / "summary.json",
    "highconf_validation": root / "exports" / "patch64_kaggle_text2mc_schem_highconf_20260529_v1" / "reports" / "export_validation.json",
}
out = {}
for key, path in paths.items():
    out[key] = json.loads(path.read_text()) if path.exists() else {"missing": True, "path": str(path)}
summary = Path(os.environ["SUMMARY"])
summary.write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, sort_keys=True))
PY
}

main() {
  exec 9>"$LOCK"
  if ! flock -n 9; then
    log "another schematic high-confidence watcher is already running"
    exit 0
  fi
  wait_for_audit
  export_highconf
  summarize
  log "schematic high-confidence shauncomino/Text2MC watcher done"
}

main "$@"
