#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/home/ubuntu/litai}"
ROOT="${ROOT:-/home/ubuntu/mc_build_data}"
RUN_ID="${RUN_ID:-dataset_hunt_20260529}"
PY="${PY:-$ROOT/venvs/mesh_voxel/bin/python}"
REPORT_DIR="$ROOT/reports/$RUN_ID"
BASE="$ROOT/external/mesh_objaverse_building_pilot_20260529"
META_JSONL="$BASE/metadata.jsonl"
PRE="$ROOT/preprocessed/mesh_objaverse_building_pilot_20260529_v1"
EXP="$ROOT/exports/patch64_mesh_objaverse_building_pilot_20260529_v1"
SUMMARY="$REPORT_DIR/mesh_objaverse_building_pilot_20260529_summary.json"

TARGET_U="TARGET_UIDS"
TARGET_UIDS="${!TARGET_U:-240}"
TARGET_ACCEPTED_U="TARGET_ACCEPTED"
TARGET_ACCEPTED="${!TARGET_ACCEPTED_U:-120}"
KEYWORDS="${OBJAVERSE_KEYWORDS:-building,house,castle,tower,church,temple,cathedral,palace,skyscraper,villa,cottage,hut,fortress,lighthouse,station,warehouse,architecture,ruin,monument,museum,mosque}"
LICENSE_ALLOW="${OBJAVERSE_LICENSE_ALLOW:-by,by-sa,cc0,public domain}"
OBJAVERSE_PROXY_URL="${OBJAVERSE_PROXY_URL:-http://127.0.0.1:10809}"
METADATA_SHARDS="${OBJAVERSE_METADATA_SHARDS:-12}"

mkdir -p "$REPORT_DIR" "$BASE"

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*"
}

ensure_runtime() {
  if [ ! -x "$PY" ]; then
    log "create mesh voxel venv"
    python3 -m venv "$ROOT/venvs/mesh_voxel"
    PY="$ROOT/venvs/mesh_voxel/bin/python"
  fi
  "$PY" - <<'PY' >/dev/null 2>&1 || "$PY" -m pip install --quiet --upgrade trimesh scipy pillow requests tqdm objaverse
import objaverse, trimesh, scipy, PIL
PY
}

enable_proxy() {
  if [ -n "${OBJAVERSE_PROXY_URL:-}" ]; then
    export http_proxy="$OBJAVERSE_PROXY_URL"
    export https_proxy="$OBJAVERSE_PROXY_URL"
    export HTTP_PROXY="$OBJAVERSE_PROXY_URL"
    export HTTPS_PROXY="$OBJAVERSE_PROXY_URL"
  fi
}

select_download() {
  ensure_runtime
  enable_proxy
  log "select and download Objaverse building-like objects"
  OBJAVERSE_BASE="$BASE/.objaverse" TARGET_UIDS="$TARGET_UIDS" KEYWORDS="$KEYWORDS" LICENSE_ALLOW="$LICENSE_ALLOW" META_JSONL="$META_JSONL" METADATA_SHARDS="$METADATA_SHARDS" "$PY" - <<'PY'
from __future__ import annotations

from collections import Counter
from pathlib import Path
import gzip
import json
import os
import re
import sys
import traceback
import urllib.request

base = Path(os.environ["OBJAVERSE_BASE"])
base.mkdir(parents=True, exist_ok=True)
os.environ["HOME"] = str(base)

import objaverse

target = int(os.environ["TARGET_UIDS"])
metadata_shards = int(os.environ.get("METADATA_SHARDS", "12"))
keywords = [item.strip().lower() for item in os.environ["KEYWORDS"].split(",") if item.strip()]
license_allow = [item.strip().lower() for item in os.environ["LICENSE_ALLOW"].split(",") if item.strip()]
meta_jsonl = Path(os.environ["META_JSONL"])
summary_path = meta_jsonl.with_suffix(".selection.json")
versioned_path = base / ".objaverse" / "hf-objaverse-v1"


def valid_gzip_json(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        with gzip.open(path, "rb") as fh:
            json.load(fh)
        return True
    except Exception:
        try:
            path.unlink()
        except OSError:
            pass
        return False


def load_hf_json_gz(rel_path: str) -> dict:
    local_path = versioned_path / rel_path
    if not valid_gzip_json(local_path):
        url = f"https://huggingface.co/datasets/allenai/objaverse/resolve/main/{rel_path}"
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = local_path.with_suffix(local_path.suffix + ".tmp")
        if tmp_path.exists():
            tmp_path.unlink()
        urllib.request.urlretrieve(url, tmp_path)
        tmp_path.replace(local_path)
    with gzip.open(local_path, "rb") as fh:
        return json.load(fh)


for rel_path in ("object-paths.json.gz", "lvis-annotations.json.gz"):
    valid_gzip_json(versioned_path / rel_path)


def text_for(row: dict) -> str:
    parts = []
    for key in ("name", "title", "description", "category", "license", "uid"):
        value = row.get(key)
        if isinstance(value, str):
            parts.append(value)
    tags = row.get("tags")
    if isinstance(tags, list):
        for item in tags:
            if isinstance(item, dict):
                parts.extend(str(v) for v in item.values() if isinstance(v, str))
            elif isinstance(item, str):
                parts.append(item)
    return "\n".join(parts).lower()


def license_ok(row: dict) -> bool:
    lic = str(row.get("license") or "").lower()
    if not lic:
        return False
    return any(token in lic for token in license_allow)


def keyword_score(row: dict) -> int:
    text = text_for(row)
    return sum(1 for word in keywords if re.search(rf"(^|[^a-z]){re.escape(word)}([^a-z]|$)", text))


annotations = {}
candidate_uids = []
category_counts = Counter()
try:
    lvis = objaverse.load_lvis_annotations()
    for category, uids in lvis.items():
        lower = category.lower().replace("_", " ")
        if any(word in lower for word in keywords):
            category_counts[category] += len(uids)
            candidate_uids.extend(uids)
    candidate_uids = list(dict.fromkeys(candidate_uids))
except Exception as exc:
    print(json.dumps({"warning": "lvis_selection_failed", "error_type": type(exc).__name__, "error": str(exc)[:300]}), flush=True)

try:
    scanned = {}
    for shard_idx in range(max(1, metadata_shards)):
        shard = f"{shard_idx // 1000:03d}-{shard_idx % 1000:03d}"
        scanned.update(load_hf_json_gz(f"metadata/{shard}.json.gz"))
        print(json.dumps({"metadata_shard": shard, "annotations_seen": len(scanned)}), flush=True)
except Exception as exc:
    payload = {
        "status": "blocked",
        "stage": "load_metadata_shards",
        "candidate_uids": len(candidate_uids),
        "partial_annotations": len(annotations),
        "error_type": type(exc).__name__,
        "error": str(exc),
        "traceback": traceback.format_exc()[-4000:],
        "proxy_url": os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY"),
    }
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    sys.exit(3)

annotations.update(scanned)

ranked = []
for uid, row in annotations.items():
    score = keyword_score(row)
    if score <= 0 or not license_ok(row):
        continue
    ranked.append((score, uid, row))
ranked.sort(key=lambda item: (item[0], int(item[2].get("likeCount") or 0), int(item[2].get("viewCount") or 0)), reverse=True)
selected = ranked[:target]
uids = [uid for _, uid, _ in selected]

try:
    paths = objaverse.load_objects(uids, download_processes=2)
except Exception as exc:
    payload = {
        "status": "blocked",
        "stage": "load_objects",
        "selected_uids": len(uids),
        "error_type": type(exc).__name__,
        "error": str(exc),
        "traceback": traceback.format_exc()[-4000:],
    }
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    sys.exit(3)

rows = []
for score, uid, row in selected:
    local_path = paths.get(uid)
    if not local_path:
        continue
    payload = dict(row)
    payload.update(
        {
            "uid": uid,
            "object_id": uid,
            "local_path": local_path,
            "keyword_score": score,
            "source_dataset": "objaverse_1_0",
            "source_page": "https://objaverse.allenai.org/",
            "source_type": "mesh",
        }
    )
    rows.append(payload)

meta_jsonl.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
summary = {
    "status": "downloaded",
    "candidate_categories": dict(category_counts.most_common(30)),
    "candidate_uids": len(candidate_uids),
    "metadata_shards_requested": metadata_shards,
    "annotations_loaded": len(annotations),
    "selected_uids": len(selected),
    "downloaded": len(rows),
    "metadata_jsonl": str(meta_jsonl),
    "proxy_url": os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY"),
}
summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
PY
}

voxelize() {
  ensure_runtime
  if [ ! -s "$META_JSONL" ]; then
    select_download
  fi
  log "voxelize Objaverse mesh pilot"
  rm -rf "$PRE"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.import_mesh_voxels \
    --input-dir "$BASE/.objaverse/.objaverse/hf-objaverse-v1/glbs" \
    --metadata-jsonl "$META_JSONL" \
    --output-dir "$PRE" \
    --source-name "mesh_objaverse_building_pilot_20260529" \
    --target-accepted "$TARGET_ACCEPTED" \
    --mode shell \
    --surface-samples "${OBJAVERSE_SURFACE_SAMPLES:-120000}" \
    --thickness "${OBJAVERSE_THICKNESS:-1}" \
    --min-voxels "${OBJAVERSE_MIN_VOXELS:-700}" \
    --max-voxels "${OBJAVERSE_MAX_VOXELS:-160000}" \
    --min-bbox-dim "${OBJAVERSE_MIN_BBOX_DIM:-5}" \
    --min-max-bbox-dim "${OBJAVERSE_MIN_MAX_BBOX_DIM:-16}" \
    --force-building-label \
    --progress-every 20
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.validate "$PRE" --reparse-count 0
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.preview "$PRE" --count 36 --seed 20260529 --panel 280
}

export_patches() {
  ensure_runtime
  if [ ! -f "$PRE/manifest.jsonl" ]; then
    voxelize
  fi
  log "export Objaverse mesh pilot patches"
  rm -rf "$EXP"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.export_patches \
    --dataset-dir "$PRE" \
    --output-dir "$EXP" \
    --patch-size 64 \
    --workers "${WORKERS:-4}" \
    --include-label building \
    --min-source-non-air 700 \
    --max-source-max-dim 64 \
    --patches-per-large 1 \
    --min-fill 0.003 \
    --min-patch-non-air 700 \
    --dedupe occupancy
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.validate_patches "$EXP" --workers "${WORKERS:-4}"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.preview_patches "$EXP" --count 36 --seed 20260529 --panel 280
}

summarize() {
  ensure_runtime
  log "summarize Objaverse mesh pilot"
  ROOT="$ROOT" REPORT_DIR="$REPORT_DIR" BASE="$BASE" PRE="$PRE" EXP="$EXP" SUMMARY="$SUMMARY" "$PY" - <<'PY'
from pathlib import Path
import json
import os

paths = {
    "selection": Path(os.environ["BASE"]) / "metadata.selection.json",
    "import": Path(os.environ["PRE"]) / "reports" / "summary.json",
    "validation": Path(os.environ["PRE"]) / "reports" / "validation.json",
    "export": Path(os.environ["EXP"]) / "reports" / "summary.json",
    "export_validation": Path(os.environ["EXP"]) / "reports" / "export_validation.json",
}
out = {}
for key, path in paths.items():
    out[key] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"missing": True, "path": str(path)}
summary = Path(os.environ["SUMMARY"])
summary.write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, sort_keys=True))
PY
}

cmd="${1:-all}"
case "$cmd" in
  select_download) select_download ;;
  voxelize) voxelize ;;
  export_patches) export_patches ;;
  summarize) summarize ;;
  all)
    select_download
    voxelize
    export_patches
    summarize
    ;;
  *)
    echo "usage: $0 [all|select_download|voxelize|export_patches|summarize]" >&2
    exit 2
    ;;
esac
