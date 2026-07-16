#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/ubuntu/mc_build_data}"
PY="${PY:-$ROOT/venvs/parquet_probe/bin/python}"
KAGGLE="${KAGGLE:-$ROOT/venvs/kaggle_cli/bin/kaggle}"
RUN_ID="${RUN_ID:-dataset_hunt_20260529}"
REPORT_DIR="$ROOT/reports/$RUN_ID"
BASE_ROOT="$ROOT/external/kaggle_candidate_schema_probe_20260529"
DEFAULT_CANDIDATES="bsig128/minecraft-dataset-for-ml namnguyen253/minecraft-schematics ripvaibhav/minecraft-npz ripvaibhav/mc-data"
CANDIDATES="${KAGGLE_SCHEMA_CANDIDATES:-$DEFAULT_CANDIDATES}"

mkdir -p "$REPORT_DIR" "$BASE_ROOT"

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*"
}

slugify() {
  printf '%s' "$1" | tr '/[:upper:]' '_[:lower:]' | tr -cs 'a-z0-9_' '_'
}

ensure_runtime() {
  if [ ! -x "$PY" ]; then
    PY=python3
  fi
  if [ ! -x "$KAGGLE" ]; then
    local venv="$ROOT/venvs/kaggle_cli"
    if [ ! -x "$venv/bin/kaggle" ]; then
      log "install Kaggle CLI in $venv"
      "$PY" -m venv "$venv"
      "$venv/bin/python" -m pip install --quiet --upgrade pip
      "$venv/bin/python" -m pip install --quiet kaggle
    fi
    KAGGLE="$venv/bin/kaggle"
  fi
  if [ ! -f "$HOME/.kaggle/access_token" ] && [ -z "${KAGGLE_API_TOKEN:-}" ] && [ ! -f "$HOME/.kaggle/kaggle.json" ] && { [ -z "${KAGGLE_USERNAME:-}" ] || [ -z "${KAGGLE_KEY:-}" ]; }; then
    log "blocked: missing Kaggle credentials"
    return 2
  fi
}

download_one() {
  local ref="$1"
  local slug="$2"
  local base="$BASE_ROOT/$slug"
  mkdir -p "$base"
  if [ -f "$base/.download_done" ]; then
    log "$ref already downloaded"
    return 0
  fi
  log "download $ref"
  "$KAGGLE" datasets download -d "$ref" -p "$base" --unzip
  find "$base" -type f | sort > "$base/files.txt"
  touch "$base/.download_done"
}

inspect_one() {
  local ref="$1"
  local slug="$2"
  local base="$BASE_ROOT/$slug"
  log "inspect $ref"
  REF="$ref" SLUG="$slug" BASE="$base" REPORT_DIR="$REPORT_DIR" "$PY" - <<'PY'
from __future__ import annotations

from collections import Counter
from pathlib import Path
import json
import os
import zipfile

import numpy as np

try:
    import h5py
except Exception:
    h5py = None

ref = os.environ["REF"]
slug = os.environ["SLUG"]
base = Path(os.environ["BASE"])
report_dir = Path(os.environ["REPORT_DIR"])


def sample_array_payload(arr: np.ndarray) -> dict:
    payload = {
        "shape": [int(v) for v in arr.shape],
        "dtype": str(arr.dtype),
        "ndim": int(arr.ndim),
        "size": int(arr.size),
    }
    if arr.size and arr.dtype.kind in "biuf" and arr.size <= 2_000_000:
        try:
            payload["min"] = float(np.nanmin(arr))
            payload["max"] = float(np.nanmax(arr))
        except Exception:
            pass
    return payload


def inspect_npz(path: Path) -> dict:
    out = {"path": path.relative_to(base).as_posix(), "status": "ok", "arrays": {}}
    try:
        arrays = np.load(path, allow_pickle=False)
        for key in arrays.files[:30]:
            out["arrays"][key] = sample_array_payload(arrays[key])
        out["array_count"] = len(arrays.files)
    except Exception as exc:
        out = {"path": path.relative_to(base).as_posix(), "status": "error", "error": f"{type(exc).__name__}: {exc}"}
    return out


def inspect_npy(path: Path) -> dict:
    out = {"path": path.relative_to(base).as_posix(), "status": "ok"}
    try:
        arr = np.load(path, allow_pickle=False)
        out["array"] = sample_array_payload(arr)
    except Exception as exc:
        out = {"path": path.relative_to(base).as_posix(), "status": "error", "error": f"{type(exc).__name__}: {exc}"}
    return out


def inspect_h5(path: Path) -> dict:
    out = {"path": path.relative_to(base).as_posix(), "status": "ok", "datasets": {}}
    if h5py is None:
        out["status"] = "error"
        out["error"] = "h5py unavailable"
        return out
    try:
        with h5py.File(path, "r") as fh:
            def visitor(name, obj):
                if len(out["datasets"]) >= 50:
                    return
                if hasattr(obj, "shape") and hasattr(obj, "dtype"):
                    out["datasets"][name] = {
                        "shape": [int(v) for v in obj.shape],
                        "dtype": str(obj.dtype),
                        "ndim": int(len(obj.shape)),
                    }
            fh.visititems(visitor)
    except Exception as exc:
        out = {"path": path.relative_to(base).as_posix(), "status": "error", "error": f"{type(exc).__name__}: {exc}"}
    return out


def inspect_zip(path: Path) -> dict:
    out = {"path": path.relative_to(base).as_posix(), "status": "ok"}
    try:
        with zipfile.ZipFile(path) as zf:
            infos = [info for info in zf.infolist() if not info.is_dir()]
            suffixes = Counter(Path(info.filename).suffix.lower() or "<none>" for info in infos)
            out.update(
                {
                    "members": len(infos),
                    "suffix_counts": dict(suffixes.most_common(30)),
                    "sample_members": [info.filename for info in infos[:50]],
                }
            )
    except Exception as exc:
        out = {"path": path.relative_to(base).as_posix(), "status": "error", "error": f"{type(exc).__name__}: {exc}"}
    return out


files = [path for path in sorted(base.rglob("*")) if path.is_file() and path.name not in {"files.txt", ".download_done"}]
suffix_counts = Counter(path.suffix.lower() or "<none>" for path in files)
schematic_suffixes = {".schem", ".schematic", ".nbt", ".litematic"}
report = {
    "ref": ref,
    "slug": slug,
    "base": str(base),
    "file_count": len(files),
    "total_bytes": int(sum(path.stat().st_size for path in files)),
    "suffix_counts": dict(suffix_counts.most_common(50)),
    "schematic_like_files": sum(1 for path in files if path.suffix.lower() in schematic_suffixes),
    "sample_files": [path.relative_to(base).as_posix() for path in files[:100]],
    "npz_samples": [inspect_npz(path) for path in files if path.suffix.lower() == ".npz"][:20],
    "npy_samples": [inspect_npy(path) for path in files if path.suffix.lower() == ".npy"][:20],
    "h5_samples": [inspect_h5(path) for path in files if path.suffix.lower() in {".h5", ".hdf5"}][:20],
    "zip_samples": [inspect_zip(path) for path in files if path.suffix.lower() == ".zip"][:20],
    "source_page": f"https://www.kaggle.com/datasets/{ref}",
}
out = report_dir / f"{slug}_schema_probe_20260529.json"
out.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, sort_keys=True))
PY
}

summarize_all() {
  log "summarize schema probes"
  REPORT_DIR="$REPORT_DIR" CANDIDATES="$CANDIDATES" "$PY" - <<'PY'
from pathlib import Path
import json
import os
import re

report_dir = Path(os.environ["REPORT_DIR"])

def slugify(ref: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", ref.replace("/", "_").lower()).strip("_")

rows = []
for ref in os.environ["CANDIDATES"].split():
    path = report_dir / f"{slugify(ref)}_schema_probe_20260529.json"
    if not path.exists():
        rows.append({"ref": ref, "missing": True})
        continue
    data = json.loads(path.read_text(encoding="utf-8"))
    rows.append(
        {
            "ref": ref,
            "file_count": data.get("file_count"),
            "total_bytes": data.get("total_bytes"),
            "suffix_counts": data.get("suffix_counts"),
            "schematic_like_files": data.get("schematic_like_files"),
            "npz_sample_count": len(data.get("npz_samples") or []),
            "h5_sample_count": len(data.get("h5_samples") or []),
            "zip_sample_count": len(data.get("zip_samples") or []),
        }
    )
out = report_dir / "kaggle_candidate_schema_probe_20260529_summary.json"
out.write_text(json.dumps({"candidates": rows}, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps({"candidates": rows}, ensure_ascii=False, sort_keys=True))
PY
}

main() {
  ensure_runtime
  for ref in $CANDIDATES; do
    slug="$(slugify "$ref")"
    download_one "$ref" "$slug"
    inspect_one "$ref" "$slug"
  done
  summarize_all
}

case "${1:-all}" in
  all) main ;;
  summarize) summarize_all ;;
  *)
    echo "usage: $0 [all|summarize]" >&2
    exit 2
    ;;
esac
