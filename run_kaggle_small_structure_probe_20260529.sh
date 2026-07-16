#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/home/ubuntu/litai}"
ROOT="${ROOT:-/home/ubuntu/mc_build_data}"
PY="${PY:-$ROOT/venvs/parquet_probe/bin/python}"
KAGGLE="${KAGGLE:-$ROOT/venvs/kaggle_cli/bin/kaggle}"
RUN_ID="${RUN_ID:-dataset_hunt_20260529}"
WORKERS="${WORKERS:-4}"
REF="${KAGGLE_SMALL_REF:-ripvaibhav/minecraft-structures}"
SLUG="${KAGGLE_SMALL_SLUG:-kaggle_ripvaibhav_minecraft_structures_20260529}"

REPORT_DIR="$ROOT/reports/$RUN_ID"
BASE="$ROOT/external/$SLUG"
META_JSONL="$BASE/metadata.jsonl"
PRE="$ROOT/preprocessed/${SLUG}_v1"
AUD="$ROOT/audits/${SLUG}_v1_p64"
EXP="$ROOT/exports/patch64_${SLUG}_highconf_v1"
QUALITY_SUMMARY="$REPORT_DIR/${SLUG}_quality_summary.json"

mkdir -p "$REPORT_DIR" "$BASE"

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*"
}

ensure_runtime() {
  if [ ! -x "$PY" ]; then
    PY=python3
  fi
  if [ ! -x "$KAGGLE" ]; then
    log "missing Kaggle CLI at $KAGGLE"
    return 2
  fi
  "$PY" - <<'PY' >/dev/null 2>&1 || "$PY" -m pip install --quiet pillow
import PIL
PY
}

download() {
  ensure_runtime
  log "download small Kaggle structure candidate $REF"
  if ! find "$BASE" -type f \( -name '*.schem' -o -name '*.schematic' -o -name '*.nbt' -o -name '*.litematic' -o -name '*.zip' \) | grep -q .; then
    "$KAGGLE" datasets download -d "$REF" -p "$BASE" --unzip
  else
    log "candidate files already present in $BASE"
  fi
}

make_metadata() {
  ensure_runtime
  log "create metadata for $REF"
  REF="$REF" BASE="$BASE" META_JSONL="$META_JSONL" REPORT_DIR="$REPORT_DIR" SLUG="$SLUG" "$PY" - <<'PY'
from __future__ import annotations

from collections import Counter
from pathlib import Path
import json
import os
import re

base = Path(os.environ["BASE"])
ref = os.environ["REF"]
slug = os.environ["SLUG"]
meta_jsonl = Path(os.environ["META_JSONL"])
report_dir = Path(os.environ["REPORT_DIR"])
suffixes = {".schem", ".schematic", ".nbt", ".litematic", ".zip"}


def clean_title(path: Path) -> str:
    text = path.stem
    text = re.sub(r"[_-]+", " ", text)
    text = re.sub(r"\bfrom abfielder\b", "from Abfielder", text, flags=re.I)
    text = re.sub(r"\bmcbuild org\b", "mcbuild.org", text, flags=re.I)
    return " ".join(text.split())


rows = []
suffix_counts: Counter[str] = Counter()
source_flags: Counter[str] = Counter()
for path in sorted(base.rglob("*")):
    if not path.is_file() or path.suffix.lower() not in suffixes:
        continue
    rel = path.relative_to(base).as_posix()
    lower = rel.lower()
    tags = ["kaggle", "minecraft", "schematic_candidate"]
    if "abfielder" in lower:
        tags.append("source_abfielder")
        source_flags["abfielder"] += 1
    if "mcbuild" in lower:
        tags.append("source_mcbuild")
        source_flags["mcbuild"] += 1
    rows.append(
        {
            "file_name": path.name,
            "local_path": str(path),
            "archive_name": rel,
            "download_name": path.name,
            "source_dataset": slug,
            "source_page": f"https://www.kaggle.com/datasets/{ref}",
            "url": f"https://www.kaggle.com/datasets/{ref}",
            "title": clean_title(path),
            "description": "Small Kaggle Minecraft schematic/litematic candidate; source and license require conservative handling.",
            "license": "unknown",
            "license_group": "unknown",
            "tags": tags,
            "source_payload_bytes": path.stat().st_size,
        }
    )
    suffix_counts[path.suffix.lower()] += 1

meta_jsonl.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
report = {
    "source": ref,
    "status": "metadata_created",
    "base": str(base),
    "metadata_jsonl": str(meta_jsonl),
    "file_count": len(rows),
    "suffix_counts": dict(sorted(suffix_counts.items())),
    "source_flags": dict(sorted(source_flags.items())),
    "license": "unknown",
}
(report_dir / f"{slug}_layout.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, sort_keys=True))
PY
}

import_audit() {
  ensure_runtime
  if [ ! -s "$META_JSONL" ]; then
    make_metadata
  fi
  log "import and audit small Kaggle structure candidate"
  rm -rf "$PRE" "$AUD"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.import_schematic_files \
    --input-dir "$BASE" \
    --metadata-jsonl "$META_JSONL" \
    --output-dir "$PRE" \
    --source-name "$SLUG" \
    --progress-every 100 \
    --max-volume "${KAGGLE_SMALL_MAX_VOLUME:-25000000}"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.audit_building_sources \
    --dataset-dir "$PRE" \
    --output-dir "$AUD" \
    --patch-size 64 \
    --workers "$WORKERS" \
    --progress-every 200 \
    --min-whole-patch-fill 0.003
}

export_highconf() {
  ensure_runtime
  if [ ! -f "$AUD/source_manifest.jsonl" ]; then
    import_audit
  fi
  log "export high-confidence patches for small Kaggle structure candidate"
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
    --min-body-score "${KAGGLE_SMALL_MIN_BODY_SCORE:-78}" \
    --max-source-max-dim "${KAGGLE_SMALL_MAX_SOURCE_DIM:-512}" \
    --patches-per-large "${KAGGLE_SMALL_PATCHES_PER_LARGE:-1}" \
    --large-crop-strategy body_grid \
    --min-fill "${KAGGLE_SMALL_MIN_FILL:-0.004}" \
    --min-patch-non-air "${KAGGLE_SMALL_MIN_PATCH_NON_AIR:-768}" \
    --dedupe block
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.validate_patches "$EXP" --workers "$WORKERS"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.preview_patches "$EXP" --count 36 --seed 20260529 --panel 280
}

summarize() {
  ensure_runtime
  SLUG="$SLUG" ROOT="$ROOT" RUN_ID="$RUN_ID" QUALITY_SUMMARY="$QUALITY_SUMMARY" "$PY" - <<'PY'
from pathlib import Path
import json
import os

root = Path(os.environ["ROOT"])
slug = os.environ["SLUG"]
paths = {
    "layout": root / "reports" / os.environ["RUN_ID"] / f"{slug}_layout.json",
    "import": root / "preprocessed" / f"{slug}_v1" / "reports" / "summary.json",
    "audit": root / "audits" / f"{slug}_v1_p64" / "reports" / "summary.json",
    "export": root / "exports" / f"patch64_{slug}_highconf_v1" / "reports" / "summary.json",
    "validation": root / "exports" / f"patch64_{slug}_highconf_v1" / "reports" / "export_validation.json",
}
out = {}
for key, path in paths.items():
    out[key] = json.loads(path.read_text()) if path.exists() else {"missing": True, "path": str(path)}
summary = Path(os.environ["QUALITY_SUMMARY"])
summary.write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, sort_keys=True))
PY
}

cmd="${1:-all}"
case "$cmd" in
  download) download ;;
  make_metadata) make_metadata ;;
  import_audit) import_audit ;;
  export_highconf) export_highconf ;;
  summarize) summarize ;;
  all)
    download
    make_metadata
    import_audit
    export_highconf
    summarize
    ;;
  *)
    cat <<'USAGE'
usage: run_kaggle_small_structure_probe_20260529.sh [all|download|make_metadata|import_audit|export_highconf|summarize]

Environment:
  KAGGLE_SMALL_REF=ripvaibhav/minecraft-structures
  KAGGLE_SMALL_SLUG=kaggle_ripvaibhav_minecraft_structures_20260529
USAGE
    exit 2
    ;;
esac
