#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/home/ubuntu/litai}"
ROOT="${ROOT:-/home/ubuntu/mc_build_data}"
if [ -z "${PY:-}" ]; then
  if [ -x "$ROOT/venvs/parquet_probe/bin/python" ]; then
    PY="$ROOT/venvs/parquet_probe/bin/python"
  else
    PY="python3"
  fi
fi
RUN_ID="${RUN_ID:-dataset_hunt_20260529}"
LOG_DIR="$ROOT/logs"
REPORT_DIR="$ROOT/reports/$RUN_ID"
KAGGLE_REF="${KAGGLE_REF:-shauncomino/minecraft-builds-dataset}"
KAGGLE_BASE="$ROOT/external/kaggle_text2mc_20260529"
KAGGLE_ARCHIVE="$KAGGLE_BASE/minecraft-builds-dataset.zip"
KAGGLE_SCHEM_DIR="$KAGGLE_BASE/schematic_like"
KAGGLE_PRE="$ROOT/preprocessed/kaggle_text2mc_20260529_v1"
KAGGLE_AUD64="$ROOT/audits/kaggle_text2mc_20260529_v1_p64"
KAGGLE_H5_PRE="$ROOT/preprocessed/kaggle_text2mc_h5_20260529_v1"
KAGGLE_H5_AUD64="$ROOT/audits/kaggle_text2mc_h5_20260529_v1_p64"
KAGGLE_H5_PATCH64="$ROOT/exports/patch64_kaggle_text2mc_h5_bodygrid_20260529_v1"
GITHUB_PRE="$ROOT/preprocessed/github_candidate_litematics_20260529_v1"
GITHUB_AUD64="$ROOT/audits/github_candidate_litematics_20260529_v1_p64"
HF_GRABCRAFT_BASE="$ROOT/external/hf_minecraft_builds_20260529"
HF_GRABCRAFT_PARQUET="$HF_GRABCRAFT_BASE/minecraft_structures.parquet"
HF_GRABCRAFT_PRE="$ROOT/preprocessed/hf_grabcraft_minecraft_builds_20260529_v1"
HF_GRABCRAFT_AUD64="$ROOT/audits/hf_grabcraft_minecraft_builds_20260529_v1_p64"
HF_GRABCRAFT_PATCH64="$ROOT/exports/patch64_hf_grabcraft_minecraft_builds_bodygrid_20260529_v1"

mkdir -p "$LOG_DIR" "$REPORT_DIR"

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*"
}

write_json() {
  local path="$1"
  local payload="$2"
  mkdir -p "$(dirname "$path")"
  printf '%s\n' "$payload" > "$path"
}

status() {
  log "host status"
  {
    echo "[HOST]"
    hostname
    echo "[TOOLS]"
    command -v "$PY" || true
    "$PY" --version || true
    command -v git || true
    command -v curl || true
    command -v wget || true
    command -v kaggle || true
    echo "[DISK]"
    df -h "$ROOT" /home/ubuntu 2>/dev/null || df -h /home/ubuntu
    echo "[ROOT]"
    du -sh "$ROOT" 2>/dev/null || true
    find "$ROOT" -maxdepth 2 -type d | sort | head -200
  } | tee "$REPORT_DIR/status.txt"
}

kaggle_metadata() {
  log "fetch Kaggle metadata for $KAGGLE_REF"
  local out="$REPORT_DIR/kaggle_text2mc_metadata.json"
  if curl -fsSL "https://www.kaggle.com/api/v1/datasets/view/$KAGGLE_REF" -o "$out"; then
    "$PY" - <<'PY'
from pathlib import Path
import json
p = Path("/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529/kaggle_text2mc_metadata.json")
data = json.loads(p.read_text())
keys = ["ref", "title", "subtitle", "totalBytes", "licenseName", "lastUpdated", "downloadCount", "usabilityRating"]
print(json.dumps({k: data.get(k) for k in keys}, ensure_ascii=False, sort_keys=True))
PY
  else
    write_json "$REPORT_DIR/kaggle_text2mc_metadata_error.json" '{"status":"error","reason":"metadata_fetch_failed"}'
    return 1
  fi
}

ensure_kaggle_cli() {
  if command -v kaggle >/dev/null 2>&1; then
    return 0
  fi
  local venv="$ROOT/venvs/kaggle_cli"
  if [ ! -x "$venv/bin/kaggle" ]; then
    log "install Kaggle CLI in venv $venv"
    "$PY" -m venv "$venv"
    "$venv/bin/python" -m pip install --quiet --upgrade pip
    "$venv/bin/python" -m pip install --quiet kaggle
  fi
  export PATH="$venv/bin:$PATH"
}

kaggle_download() {
  log "prepare Kaggle download for $KAGGLE_REF"
  mkdir -p "$KAGGLE_BASE"
  if [ ! -f "$HOME/.kaggle/access_token" ] && [ -z "${KAGGLE_API_TOKEN:-}" ] && [ ! -f "$HOME/.kaggle/kaggle.json" ] && { [ -z "${KAGGLE_USERNAME:-}" ] || [ -z "${KAGGLE_KEY:-}" ]; }; then
    write_json "$REPORT_DIR/kaggle_text2mc_blocked.json" '{"status":"blocked","reason":"missing_kaggle_api_credentials","expected":"~/.kaggle/access_token, KAGGLE_API_TOKEN, ~/.kaggle/kaggle.json, or KAGGLE_USERNAME/KAGGLE_KEY"}'
    log "blocked: missing Kaggle API credentials"
    return 2
  fi
  ensure_kaggle_cli
  chmod 600 "$HOME/.kaggle/access_token" 2>/dev/null || true
  chmod 600 "$HOME/.kaggle/kaggle.json" 2>/dev/null || true
  if [ "${KAGGLE_UNZIP:-0}" = "1" ]; then
    kaggle datasets download -d "$KAGGLE_REF" -p "$KAGGLE_BASE" --unzip
  else
    kaggle datasets download -d "$KAGGLE_REF" -p "$KAGGLE_BASE"
  fi
  find "$KAGGLE_BASE" -type f > "$REPORT_DIR/kaggle_text2mc_files.txt"
  kaggle_zip_layout || true
}

kaggle_zip_layout() {
  log "scan Kaggle archive layout"
  if [ ! -f "$KAGGLE_ARCHIVE" ]; then
    write_json "$REPORT_DIR/kaggle_text2mc_zip_layout_error.json" '{"status":"missing_archive"}'
    return 2
  fi
  "$PY" - <<'PY'
from pathlib import Path
from collections import Counter
import json
import zipfile
archive = Path("/home/ubuntu/mc_build_data/external/kaggle_text2mc_20260529/minecraft-builds-dataset.zip")
suffix = Counter()
top = Counter()
schem_like = []
level_dats = []
total_size = 0
h5_members = []
csv_members = []
tok2block_members = []
with zipfile.ZipFile(archive) as zf:
    infos = [info for info in zf.infolist() if not info.is_dir()]
    for info in infos:
        p = Path(info.filename)
        suffix[p.suffix.lower() or "<none>"] += 1
        top[p.parts[0] if p.parts else ""] += 1
        total_size += int(info.file_size)
        if p.suffix.lower() in {".schem", ".schematic", ".nbt", ".litematic", ".zip"}:
            schem_like.append(info.filename)
        if p.name.lower() == "level.dat":
            level_dats.append(info.filename)
        if p.suffix.lower() in {".h5", ".hdf5"}:
            h5_members.append(info.filename)
        if p.name == "processed_build_dataframe.csv":
            csv_members.append(info.filename)
        if p.name == "tok2block.json":
            tok2block_members.append(info.filename)
report = {
    "status": "archive_scanned",
    "archive_bytes": archive.stat().st_size,
    "members": len(infos),
    "uncompressed_bytes": total_size,
    "suffix_counts": dict(suffix.most_common()),
    "top_level_counts": dict(top.most_common(50)),
    "schematic_like_members": len(schem_like),
    "world_save_level_dat_files": len(level_dats),
    "h5_members": len(h5_members),
    "metadata_csv_members": csv_members,
    "tok2block_members": tok2block_members,
    "sample_schematic_like_members": schem_like[:200],
    "sample_h5_members": h5_members[:200],
    "sample_level_dat_members": level_dats[:200],
}
out = Path("/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529/kaggle_text2mc_file_layout.json")
out.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
print(json.dumps(report, ensure_ascii=False, sort_keys=True))
PY
}

kaggle_extract_schematic_like() {
  log "extract schematic-like Kaggle archive members"
  if [ ! -f "$KAGGLE_ARCHIVE" ]; then
    log "missing $KAGGLE_ARCHIVE"
    return 2
  fi
  rm -rf "$KAGGLE_SCHEM_DIR"
  mkdir -p "$KAGGLE_SCHEM_DIR"
  "$PY" - <<'PY'
from pathlib import Path
import json
import shutil
import zipfile

archive = Path("/home/ubuntu/mc_build_data/external/kaggle_text2mc_20260529/minecraft-builds-dataset.zip")
out_dir = Path("/home/ubuntu/mc_build_data/external/kaggle_text2mc_20260529/schematic_like")
report_dir = Path("/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529")
supported = {".schem", ".schematic", ".nbt", ".litematic", ".zip"}
metadata = []
counts = {}
with zipfile.ZipFile(archive) as zf:
    for info in zf.infolist():
        if info.is_dir():
            continue
        src_name = info.filename
        suffix = Path(src_name).suffix.lower()
        if suffix not in supported:
            continue
        safe = src_name.replace("\\", "/").lstrip("/")
        dst = out_dir / safe
        dst.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as src, open(dst, "wb") as fh:
            shutil.copyfileobj(src, fh)
        counts[suffix or "<none>"] = counts.get(suffix or "<none>", 0) + 1
        metadata.append({
            "archive_name": src_name,
            "file_name": Path(src_name).name,
            "local_path": str(dst),
            "source_page": "https://www.kaggle.com/datasets/shauncomino/minecraft-builds-dataset",
            "source_dataset": "shauncomino/minecraft-builds-dataset",
            "license": "MIT",
            "title": Path(src_name).stem,
            "bytes": int(info.file_size),
        })
(out_dir / "metadata.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in metadata), encoding="utf-8")
summary = {
    "status": "extracted",
    "files": len(metadata),
    "suffix_counts": counts,
    "bytes": sum(row["bytes"] for row in metadata),
    "sample_files": [row["archive_name"] for row in metadata[:200]],
}
(report_dir / "kaggle_text2mc_schematic_extract.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
PY
}

kaggle_import_audit() {
  log "import and audit Kaggle schematic-like files"
  if [ -d "$KAGGLE_SCHEM_DIR" ]; then
    local import_input="$KAGGLE_SCHEM_DIR"
    local metadata="$KAGGLE_SCHEM_DIR/metadata.jsonl"
  else
    local import_input="$KAGGLE_BASE"
    local metadata=""
  fi
  if [ ! -d "$import_input" ]; then
    log "missing $import_input; run kaggle_download and kaggle_extract_schematic_like first"
    return 2
  fi
  rm -rf "$KAGGLE_PRE" "$KAGGLE_AUD64"
  local metadata_args=()
  if [ -n "$metadata" ] && [ -f "$metadata" ]; then
    metadata_args=(--metadata-jsonl "$metadata")
  fi
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.import_schematic_files \
    --input-dir "$import_input" \
    "${metadata_args[@]}" \
    --output-dir "$KAGGLE_PRE" \
    --source-name kaggle_text2mc_20260529 \
    --progress-every 250
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.audit_building_sources \
    --dataset-dir "$KAGGLE_PRE" \
    --output-dir "$KAGGLE_AUD64" \
    --patch-size 64 \
    --workers "${WORKERS:-16}" \
    --progress-every 500 \
    --min-whole-patch-fill 0.003
}

kaggle_import_h5_audit() {
  log "import and audit Kaggle text2mc HDF5 files"
  if [ ! -f "$KAGGLE_ARCHIVE" ]; then
    log "missing $KAGGLE_ARCHIVE; run kaggle_download first"
    return 2
  fi
  local tok2block="$KAGGLE_BASE/tok2block.json"
  local metadata_csv="$KAGGLE_BASE/processed_build_dataframe.csv"
  if [ ! -f "$tok2block" ] || [ ! -f "$metadata_csv" ]; then
    log "extract metadata files from Kaggle archive"
    "$PY" - <<'PY'
from pathlib import Path
import shutil
import zipfile

archive = Path("/home/ubuntu/mc_build_data/external/kaggle_text2mc_20260529/minecraft-builds-dataset.zip")
base = archive.parent
wanted = {"tok2block.json", "processed_build_dataframe.csv"}
with zipfile.ZipFile(archive) as zf:
    names = {Path(info.filename).name: info for info in zf.infolist() if Path(info.filename).name in wanted}
    missing = sorted(wanted - set(names))
    if missing:
        raise FileNotFoundError(f"missing metadata members in archive: {missing}")
    for name, info in names.items():
        with zf.open(info) as src, open(base / name, "wb") as dst:
            shutil.copyfileobj(src, dst)
        print(f"extracted {info.filename} -> {base / name}")
PY
  fi
  rm -rf "$KAGGLE_H5_PRE" "$KAGGLE_H5_AUD64"
  PYTHONPATH="$REPO" /home/ubuntu/mc_build_data/venvs/h5_import/bin/python -m mc_preprocess.import_text2mc_h5 \
    --input-zip "$KAGGLE_ARCHIVE" \
    --tok2block "$tok2block" \
    --metadata-csv "$metadata_csv" \
    --output-dir "$KAGGLE_H5_PRE" \
    --source-name kaggle_text2mc_h5_20260529 \
    --progress-every 100 \
    --max-volume "${KAGGLE_H5_MAX_VOLUME:-25000000}"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.audit_building_sources \
    --dataset-dir "$KAGGLE_H5_PRE" \
    --output-dir "$KAGGLE_H5_AUD64" \
    --patch-size 64 \
    --workers "${WORKERS:-16}" \
    --progress-every 500 \
    --min-whole-patch-fill 0.003
}

kaggle_export_h5_bodygrid_patches() {
  log "export 64^3 body-grid patches from Kaggle text2mc HDF5 audit"
  if [ ! -f "$KAGGLE_H5_AUD64/source_manifest.jsonl" ]; then
    log "missing $KAGGLE_H5_AUD64/source_manifest.jsonl; run kaggle_import_h5_audit first"
    return 2
  fi
  rm -rf "$KAGGLE_H5_PATCH64"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.export_patches \
    --dataset-dir "$KAGGLE_H5_PRE" \
    --source-manifest "$KAGGLE_H5_AUD64/source_manifest.jsonl" \
    --output-dir "$KAGGLE_H5_PATCH64" \
    --patch-size 64 \
    --workers "${WORKERS:-16}" \
    --include-label building \
    --min-body-score "${KAGGLE_H5_MIN_BODY_SCORE:-58}" \
    --max-source-max-dim "${KAGGLE_H5_MAX_SOURCE_DIM:-512}" \
    --patches-per-large "${KAGGLE_H5_PATCHES_PER_LARGE:-8}" \
    --large-crop-strategy body_grid \
    --min-fill "${KAGGLE_H5_MIN_FILL:-0.003}" \
    --min-patch-non-air "${KAGGLE_H5_MIN_PATCH_NON_AIR:-512}" \
    --dedupe block
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.validate_patches "$KAGGLE_H5_PATCH64" --workers "${WORKERS:-16}"
}

github_existing_import_audit() {
  log "import and audit existing GitHub candidate downloads"
  local input="$ROOT/external/candidate_downloads_20260527/unpacked"
  if [ ! -d "$input" ]; then
    log "missing $input"
    return 2
  fi
  rm -rf "$GITHUB_PRE" "$GITHUB_AUD64"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.import_schematic_files \
    --input-dir "$input" \
    --output-dir "$GITHUB_PRE" \
    --source-name github_candidate_litematics_20260529 \
    --progress-every 25
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.audit_building_sources \
    --dataset-dir "$GITHUB_PRE" \
    --output-dir "$GITHUB_AUD64" \
    --patch-size 64 \
    --workers "${WORKERS:-16}" \
    --progress-every 25 \
    --min-whole-patch-fill 0.003
}

ensure_parquet_venv() {
  local venv="$ROOT/venvs/parquet_probe"
  if [ ! -x "$venv/bin/python" ]; then
    log "install parquet dependencies in venv $venv"
    "$PY" -m venv "$venv"
    "$venv/bin/python" -m pip install --quiet --upgrade pip
    "$venv/bin/python" -m pip install --quiet pyarrow pandas
  fi
}

hf_grabcraft_download() {
  log "download Hugging Face mattismegevand/minecraft_builds"
  mkdir -p "$HF_GRABCRAFT_BASE"
  "$PY" - <<'PY'
from pathlib import Path
import requests

base = Path("/home/ubuntu/mc_build_data/external/hf_minecraft_builds_20260529")
base.mkdir(parents=True, exist_ok=True)
for name in ("README.md", "pages.txt", "minecraft_structures.parquet"):
    path = base / name
    if path.exists() and path.stat().st_size > 0:
        print({"file": name, "status": "exists", "bytes": path.stat().st_size})
        continue
    url = f"https://huggingface.co/datasets/mattismegevand/minecraft_builds/resolve/main/{name}"
    tmp = path.with_suffix(path.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
    tmp.replace(path)
    print({"file": name, "status": "downloaded", "bytes": path.stat().st_size})
PY
}

hf_grabcraft_import_audit() {
  log "import and audit Hugging Face GrabCraft Parquet blueprints"
  if [ ! -f "$HF_GRABCRAFT_PARQUET" ]; then
    hf_grabcraft_download
  fi
  ensure_parquet_venv
  rm -rf "$HF_GRABCRAFT_PRE" "$HF_GRABCRAFT_AUD64"
  PYTHONPATH="$REPO" "$ROOT/venvs/parquet_probe/bin/python" -m mc_preprocess.import_grabcraft_parquet \
    --parquet "$HF_GRABCRAFT_PARQUET" \
    --output-dir "$HF_GRABCRAFT_PRE" \
    --progress-every 500
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.audit_building_sources \
    --dataset-dir "$HF_GRABCRAFT_PRE" \
    --output-dir "$HF_GRABCRAFT_AUD64" \
    --patch-size 64 \
    --workers "${WORKERS:-16}" \
    --progress-every 500 \
    --min-whole-patch-fill 0.003
}

hf_grabcraft_export_bodygrid_patches() {
  log "export 64^3 body-grid patches from Hugging Face GrabCraft audit"
  if [ ! -f "$HF_GRABCRAFT_AUD64/source_manifest.jsonl" ]; then
    log "missing $HF_GRABCRAFT_AUD64/source_manifest.jsonl; run hf_grabcraft_import_audit first"
    return 2
  fi
  rm -rf "$HF_GRABCRAFT_PATCH64"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.export_patches \
    --dataset-dir "$HF_GRABCRAFT_PRE" \
    --source-manifest "$HF_GRABCRAFT_AUD64/source_manifest.jsonl" \
    --output-dir "$HF_GRABCRAFT_PATCH64" \
    --patch-size 64 \
    --workers "${WORKERS:-16}" \
    --include-label building \
    --exclude-label redstone \
    --exclude-label sculpture \
    --exclude-label vehicle \
    --min-body-score "${HF_GRABCRAFT_MIN_BODY_SCORE:-58}" \
    --max-source-max-dim "${HF_GRABCRAFT_MAX_SOURCE_DIM:-512}" \
    --patches-per-large "${HF_GRABCRAFT_PATCHES_PER_LARGE:-8}" \
    --large-crop-strategy body_grid \
    --min-fill "${HF_GRABCRAFT_MIN_FILL:-0.003}" \
    --min-patch-non-air "${HF_GRABCRAFT_MIN_PATCH_NON_AIR:-512}" \
    --dedupe block
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.validate_patches "$HF_GRABCRAFT_PATCH64" --workers "${WORKERS:-16}"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.preview_patches "$HF_GRABCRAFT_PATCH64" --count 24 --seed 20260529
}

summarize() {
  log "write source quality summary"
  "$PY" - <<'PY'
from pathlib import Path
import json

paths = {
    "kaggle_metadata": "/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529/kaggle_text2mc_metadata.json",
    "kaggle_blocked": "/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529/kaggle_text2mc_blocked.json",
    "kaggle_file_layout": "/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529/kaggle_text2mc_file_layout.json",
    "kaggle_schematic_extract": "/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529/kaggle_text2mc_schematic_extract.json",
    "kaggle_import": "/home/ubuntu/mc_build_data/preprocessed/kaggle_text2mc_20260529_v1/reports/summary.json",
    "kaggle_audit64": "/home/ubuntu/mc_build_data/audits/kaggle_text2mc_20260529_v1_p64/reports/summary.json",
    "kaggle_h5_import": "/home/ubuntu/mc_build_data/preprocessed/kaggle_text2mc_h5_20260529_v1/reports/summary.json",
    "kaggle_h5_audit64": "/home/ubuntu/mc_build_data/audits/kaggle_text2mc_h5_20260529_v1_p64/reports/summary.json",
    "kaggle_h5_patch64": "/home/ubuntu/mc_build_data/exports/patch64_kaggle_text2mc_h5_bodygrid_20260529_v1/reports/summary.json",
    "kaggle_h5_patch64_validation": "/home/ubuntu/mc_build_data/exports/patch64_kaggle_text2mc_h5_bodygrid_20260529_v1/reports/export_validation.json",
    "github_import": "/home/ubuntu/mc_build_data/preprocessed/github_candidate_litematics_20260529_v1/reports/summary.json",
    "github_audit64": "/home/ubuntu/mc_build_data/audits/github_candidate_litematics_20260529_v1_p64/reports/summary.json",
    "hf_grabcraft_import": "/home/ubuntu/mc_build_data/preprocessed/hf_grabcraft_minecraft_builds_20260529_v1/reports/summary.json",
    "hf_grabcraft_audit64": "/home/ubuntu/mc_build_data/audits/hf_grabcraft_minecraft_builds_20260529_v1_p64/reports/summary.json",
    "hf_grabcraft_patch64": "/home/ubuntu/mc_build_data/exports/patch64_hf_grabcraft_minecraft_builds_bodygrid_20260529_v1/reports/summary.json",
    "hf_grabcraft_patch64_validation": "/home/ubuntu/mc_build_data/exports/patch64_hf_grabcraft_minecraft_builds_bodygrid_20260529_v1/reports/export_validation.json",
}
summary = {}
for key, raw in paths.items():
    p = Path(raw)
    if p.exists():
        try:
            summary[key] = json.loads(p.read_text())
        except Exception as exc:
            summary[key] = {"read_error": type(exc).__name__, "path": raw}
    else:
        summary[key] = {"missing": True, "path": raw}
out = Path("/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529/source_quality_summary.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
print(json.dumps({"output": str(out)}, sort_keys=True))
PY
}

usage() {
  cat <<'EOF'
Usage:
  run_cpu_dataset_hunt_20260529.sh status
  run_cpu_dataset_hunt_20260529.sh kaggle_metadata
  run_cpu_dataset_hunt_20260529.sh kaggle_download
  run_cpu_dataset_hunt_20260529.sh kaggle_zip_layout
  run_cpu_dataset_hunt_20260529.sh kaggle_extract_schematic_like
  run_cpu_dataset_hunt_20260529.sh kaggle_import_audit
  run_cpu_dataset_hunt_20260529.sh kaggle_import_h5_audit
  run_cpu_dataset_hunt_20260529.sh kaggle_export_h5_bodygrid_patches
  run_cpu_dataset_hunt_20260529.sh github_existing_import_audit
  run_cpu_dataset_hunt_20260529.sh hf_grabcraft_download
  run_cpu_dataset_hunt_20260529.sh hf_grabcraft_import_audit
  run_cpu_dataset_hunt_20260529.sh hf_grabcraft_export_bodygrid_patches
  run_cpu_dataset_hunt_20260529.sh summarize
  run_cpu_dataset_hunt_20260529.sh all_light

Notes:
  - kaggle_download requires ~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY.
  - This script intentionally does not contain passwords, proxy URLs, or banned-site crawlers.
EOF
}

main() {
  local cmd="${1:-usage}"
  case "$cmd" in
    status) status ;;
    kaggle_metadata) kaggle_metadata ;;
    kaggle_download) kaggle_download ;;
    kaggle_zip_layout) kaggle_zip_layout ;;
    kaggle_extract_schematic_like) kaggle_extract_schematic_like ;;
    kaggle_import_audit) kaggle_import_audit ;;
    kaggle_import_h5_audit) kaggle_import_h5_audit ;;
    kaggle_export_h5_bodygrid_patches) kaggle_export_h5_bodygrid_patches ;;
    github_existing_import_audit) github_existing_import_audit ;;
    hf_grabcraft_download) hf_grabcraft_download ;;
    hf_grabcraft_import_audit) hf_grabcraft_import_audit ;;
    hf_grabcraft_export_bodygrid_patches) hf_grabcraft_export_bodygrid_patches ;;
    summarize) summarize ;;
    all_light)
      status
      kaggle_metadata || true
      kaggle_download || true
      github_existing_import_audit || true
      summarize
      ;;
    usage|-h|--help) usage ;;
    *) usage; return 2 ;;
  esac
}

main "$@"
