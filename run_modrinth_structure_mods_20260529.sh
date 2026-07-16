#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/home/ubuntu/litai}"
ROOT="${ROOT:-/home/ubuntu/mc_build_data}"
PY="${PY:-$ROOT/venvs/parquet_probe/bin/python}"
RUN_ID="${RUN_ID:-dataset_hunt_20260529}"
REPORT_DIR="$ROOT/reports/$RUN_ID"
BASE="$ROOT/external/modrinth_structure_mods_20260529"
JAR_DIR="$BASE/jars"
STRUCT_DIR="$BASE/structures"
META_JSONL="$BASE/metadata.jsonl"
DISCOVERY_JSON="$REPORT_DIR/modrinth_structure_discovery_20260529.json"
EXTRACT_REPORT="$REPORT_DIR/modrinth_structure_mods_extract_20260529.json"
PRE="$ROOT/preprocessed/modrinth_structure_mods_20260529_v1"
AUD="$ROOT/audits/modrinth_structure_mods_20260529_v1_p64"
EXP="$ROOT/exports/patch64_modrinth_structure_mods_highconf_20260529_v1"
CURATED_MANIFEST="$AUD/source_manifest_curated_noassembly.jsonl"
CURATED_EXP="$ROOT/exports/patch64_modrinth_structure_mods_curated_20260529_v1"
CURATED_REPORT="$REPORT_DIR/modrinth_structure_mods_curated_filter_20260529.json"

mkdir -p "$REPORT_DIR" "$BASE" "$JAR_DIR" "$STRUCT_DIR"

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*"
}

ensure_runtime() {
  if [ ! -x "$PY" ]; then
    PY=python3
  fi
  "$PY" - <<'PY' >/dev/null 2>&1 || "$PY" -m pip install --quiet pillow
import PIL
PY
}

discover_extract() {
  ensure_runtime
  log "download selected Modrinth structure mods and extract NBT structures"
  rm -rf "$STRUCT_DIR"
  mkdir -p "$STRUCT_DIR"
  "$PY" - <<'PY'
from __future__ import annotations

from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen
import hashlib
import json
import os
import shutil
import time
import zipfile

ROOT = Path(os.environ.get("ROOT", "/home/ubuntu/mc_build_data"))
REPORT_DIR = ROOT / "reports" / os.environ.get("RUN_ID", "dataset_hunt_20260529")
BASE = ROOT / "external" / "modrinth_structure_mods_20260529"
JAR_DIR = BASE / "jars"
STRUCT_DIR = BASE / "structures"
META_JSONL = BASE / "metadata.jsonl"
DISCOVERY_JSON = REPORT_DIR / "modrinth_structure_discovery_20260529.json"
EXTRACT_REPORT = REPORT_DIR / "modrinth_structure_mods_extract_20260529.json"

max_projects = int(os.environ.get("MODRINTH_MAX_PROJECTS", "24"))
max_jar_mb = float(os.environ.get("MODRINTH_MAX_JAR_MB", "90"))
license_groups = {
    item.strip()
    for item in os.environ.get("MODRINTH_LICENSE_GROUPS", "preferred_open").split(",")
    if item.strip()
}
headers = {"User-Agent": "litai-dataset-research/0.1 (small-scale open structure extraction)"}
keywords = (
    "structure",
    "structures",
    "village",
    "dungeon",
    "castle",
    "tower",
    "ruin",
    "ruins",
    "fortress",
    "building",
    "build",
    "town",
    "house",
    "mansion",
    "temple",
    "settlement",
    "stronghold",
    "nether",
)
soft_exclude = ("api", "library", "optimizer", "tweaks", "delight", "chef", "guard")


def get_json(url: str):
    req = Request(url, headers=headers)
    with urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8"))


def safe_name(text: str) -> str:
    out = []
    for ch in text.lower():
        if ch.isalnum():
            out.append(ch)
        elif ch in "-_.":
            out.append(ch)
        else:
            out.append("-")
    name = "".join(out).strip("-")
    while "--" in name:
        name = name.replace("--", "-")
    return name or "item"


def score_project(row: dict) -> tuple[int, int]:
    text = " ".join(str(row.get(k) or "") for k in ("slug", "title", "description")).lower()
    cats = " ".join(str(x).lower() for x in row.get("categories") or [])
    kw = sum(1 for key in keywords if key in text or key in cats)
    penalty = sum(1 for key in soft_exclude if key in text)
    downloads = int(row.get("downloads") or 0)
    return (kw - penalty, downloads)


if not DISCOVERY_JSON.exists():
    raise FileNotFoundError(f"missing discovery JSON: {DISCOVERY_JSON}")

BASE.mkdir(parents=True, exist_ok=True)
JAR_DIR.mkdir(parents=True, exist_ok=True)
STRUCT_DIR.mkdir(parents=True, exist_ok=True)
discovery = json.loads(DISCOVERY_JSON.read_text(encoding="utf-8"))
projects = discovery.get("top_projects", [])
projects = [p for p in projects if p.get("license_group") in license_groups]
projects = [p for p in projects if score_project(p)[0] > 0]
projects.sort(key=score_project, reverse=True)
projects = projects[:max_projects]

metadata_rows: list[dict] = []
project_reports: list[dict] = []
seen_members: set[tuple[str, str]] = set()

for idx, project in enumerate(projects, 1):
    slug = project.get("slug") or project.get("project_id")
    project_id = project.get("project_id") or slug
    title = project.get("title") or slug
    license_id = project.get("license") or ""
    if not slug:
        continue
    report = {
        "slug": slug,
        "project_id": project_id,
        "title": title,
        "license": license_id,
        "license_group": project.get("license_group"),
        "status": "pending",
        "downloaded_files": 0,
        "extracted_structures": 0,
        "skipped_reason": None,
    }
    try:
        versions = get_json(f"https://api.modrinth.com/v2/project/{quote(str(slug))}/version")
        time.sleep(0.35)
        chosen = None
        for version in versions:
            if version.get("version_type") not in (None, "release"):
                continue
            files = version.get("files") or []
            primary = [f for f in files if f.get("primary")]
            ordered = primary + [f for f in files if f not in primary]
            for file_info in ordered:
                filename = file_info.get("filename") or ""
                url = file_info.get("url")
                size = int(file_info.get("size") or 0)
                if not filename.endswith(".jar") or not url:
                    continue
                if size > max_jar_mb * 1024 * 1024:
                    continue
                chosen = (version, file_info)
                break
            if chosen:
                break
        if not chosen:
            report["status"] = "skipped"
            report["skipped_reason"] = "no_release_jar_under_size_limit"
            project_reports.append(report)
            continue

        version, file_info = chosen
        filename = file_info.get("filename") or f"{slug}.jar"
        jar_name = f"{safe_name(str(slug))}__{safe_name(str(version.get('version_number') or version.get('id') or 'version'))}__{safe_name(filename)}"
        jar_path = JAR_DIR / jar_name
        if not jar_path.exists() or jar_path.stat().st_size != int(file_info.get("size") or jar_path.stat().st_size):
            req = Request(file_info["url"], headers=headers)
            with urlopen(req, timeout=120) as resp, open(jar_path, "wb") as fh:
                shutil.copyfileobj(resp, fh)
            time.sleep(0.4)
        report["downloaded_files"] = 1
        report["jar_path"] = str(jar_path)
        report["version_id"] = version.get("id")
        report["version_number"] = version.get("version_number")
        report["game_versions"] = version.get("game_versions")

        extracted = 0
        with zipfile.ZipFile(jar_path) as zf:
            members = [
                info
                for info in zf.infolist()
                if not info.is_dir()
                and info.filename.endswith(".nbt")
                and info.filename.startswith("data/")
                and ("/structures/" in info.filename or "/structure/" in info.filename)
            ]
            for info in members:
                key = (str(slug), info.filename)
                if key in seen_members:
                    continue
                seen_members.add(key)
                digest = hashlib.sha1(f"{slug}\0{info.filename}\0{info.file_size}".encode("utf-8")).hexdigest()[:12]
                out_name = f"{safe_name(str(slug))}__{digest}__{safe_name(Path(info.filename).name)}"
                out_dir = STRUCT_DIR / safe_name(str(slug))
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / out_name
                with zf.open(info) as src, open(out_path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                rel_title = Path(info.filename).with_suffix("").as_posix().replace("/", " ")
                metadata_rows.append(
                    {
                        "file_name": out_name,
                        "local_path": str(out_path),
                        "archive_name": info.filename,
                        "download_name": filename,
                        "url": file_info.get("url"),
                        "download_url": file_info.get("url"),
                        "source_page": project.get("project_url") or f"https://modrinth.com/mod/{slug}",
                        "source_dataset": "modrinth_structure_mods_20260529",
                        "project_slug": slug,
                        "project_id": project_id,
                        "version_id": version.get("id"),
                        "version_number": version.get("version_number"),
                        "license": license_id,
                        "license_group": project.get("license_group"),
                        "title": f"{title} {rel_title}",
                        "description": project.get("description"),
                        "tags": ["modrinth", "structure_mod", str(slug)] + list(project.get("categories") or []),
                        "source_payload_bytes": int(info.file_size),
                    }
                )
                extracted += 1
        report["status"] = "ok"
        report["extracted_structures"] = extracted
    except Exception as exc:
        report["status"] = "error"
        report["error_type"] = type(exc).__name__
        report["error"] = str(exc)[:500]
    project_reports.append(report)
    print(json.dumps({"project": idx, "slug": slug, "status": report["status"], "extracted": report["extracted_structures"]}, sort_keys=True), flush=True)

META_JSONL.write_text(
    "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in metadata_rows),
    encoding="utf-8",
)
summary = {
    "status": "extracted",
    "source": "Modrinth API selected open structure mods",
    "license_groups": sorted(license_groups),
    "max_projects": max_projects,
    "selected_projects": len(projects),
    "downloaded_projects": sum(1 for row in project_reports if row.get("downloaded_files")),
    "extracted_structures": len(metadata_rows),
    "projects": project_reports,
    "metadata_jsonl": str(META_JSONL),
    "structures_dir": str(STRUCT_DIR),
}
EXTRACT_REPORT.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps({k: summary[k] for k in ("selected_projects", "downloaded_projects", "extracted_structures")}, sort_keys=True))
PY
}

import_audit() {
  ensure_runtime
  if [ ! -s "$META_JSONL" ]; then
    log "missing metadata at $META_JSONL; run discover_extract first"
    return 2
  fi
  log "import Modrinth structure NBT files"
  rm -rf "$PRE" "$AUD"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.import_schematic_files \
    --input-dir "$STRUCT_DIR" \
    --metadata-jsonl "$META_JSONL" \
    --output-dir "$PRE" \
    --source-name modrinth_structure_mods_20260529 \
    --progress-every 100 \
    --max-volume "${MODRINTH_MAX_VOLUME:-25000000}"
  log "audit Modrinth structure NBT files"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.audit_building_sources \
    --dataset-dir "$PRE" \
    --output-dir "$AUD" \
    --patch-size 64 \
    --workers "${WORKERS:-12}" \
    --progress-every 200 \
    --min-whole-patch-fill 0.003
}

export_highconf() {
  ensure_runtime
  if [ ! -f "$AUD/source_manifest.jsonl" ]; then
    log "missing $AUD/source_manifest.jsonl; run import_audit first"
    return 2
  fi
  log "export high-confidence Modrinth structure patches"
  rm -rf "$EXP"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.export_patches \
    --dataset-dir "$PRE" \
    --source-manifest "$AUD/source_manifest.jsonl" \
    --output-dir "$EXP" \
    --patch-size 64 \
    --workers "${WORKERS:-12}" \
    --include-label building \
    --exclude-label redstone \
    --exclude-label sculpture \
    --exclude-label vehicle \
    --exclude-label natural \
    --exclude-label tree_or_vegetation \
    --exclude-label pixel_art \
    --exclude-label flat_art_or_map \
    --include-body-tier strict \
    --min-body-score "${MODRINTH_MIN_BODY_SCORE:-74}" \
    --max-source-max-dim "${MODRINTH_MAX_SOURCE_DIM:-512}" \
    --patches-per-large "${MODRINTH_PATCHES_PER_LARGE:-4}" \
    --large-crop-strategy body_grid \
    --min-fill "${MODRINTH_MIN_FILL:-0.003}" \
    --min-patch-non-air "${MODRINTH_MIN_PATCH_NON_AIR:-512}" \
    --dedupe block
  log "validate high-confidence Modrinth patches"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.validate_patches "$EXP" --workers "${WORKERS:-12}"
  log "render high-confidence Modrinth preview"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.preview_patches "$EXP" --count 36 --seed 20260529 --panel 280
}

curate_manifest() {
  ensure_runtime
  if [ ! -f "$AUD/source_manifest.jsonl" ]; then
    log "missing $AUD/source_manifest.jsonl; run import_audit first"
    return 2
  fi
  log "curate Modrinth source manifest with project caps and assembly filters"
  "$PY" - <<'PY'
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import json
import os
import re

root = Path(os.environ.get("ROOT", "/home/ubuntu/mc_build_data"))
run_id = os.environ.get("RUN_ID", "dataset_hunt_20260529")
src = root / "audits" / "modrinth_structure_mods_20260529_v1_p64" / "source_manifest.jsonl"
out = root / "audits" / "modrinth_structure_mods_20260529_v1_p64" / "source_manifest_curated_noassembly.jsonl"
report_path = root / "reports" / run_id / "modrinth_structure_mods_curated_filter_20260529.json"

bad_terms = re.compile(
    os.environ.get(
        "MODRINTH_CURATED_BAD_TERMS",
        r"\b(road|street|crossing|corner|staircase|three_way|variant_|fundament|base bottom|bottom|pillar|bridge_pillar|railway|lab|factory|works|zavod|drukarnia|azovstal|secret_lab|gate$|special corner|special three_way|special staircase)\b",
    ),
    re.IGNORECASE,
)
exclude_labels = {
    item.strip()
    for item in os.environ.get(
        "MODRINTH_CURATED_EXCLUDE_LABELS",
        "redstone,natural,tree_or_vegetation,pixel_art,flat_art_or_map,vehicle,sculpture",
    ).split(",")
    if item.strip()
}
project_limit_default = int(os.environ.get("MODRINTH_CURATED_PROJECT_LIMIT_DEFAULT", "16"))
project_caps = {
    "Bygone Nether": 8,
    "Cozy Cabins and Cottages": 8,
    "Create:structures": 8,
    "Dungeons Enhanced": 14,
    "MVS - Moog's Voyager Structures": 10,
    "flying_castles": 8,
    "kogtyv-Towny and Village": 18,
}
for spec in os.environ.get("MODRINTH_CURATED_PROJECT_CAPS", "").split(","):
    if not spec.strip() or "=" not in spec:
        continue
    name, value = spec.split("=", 1)
    project_caps[name.strip()] = int(value)

non_air_min = int(os.environ.get("MODRINTH_CURATED_NON_AIR_MIN", "1200"))
non_air_max = int(os.environ.get("MODRINTH_CURATED_NON_AIR_MAX", "32000"))
max_thin_axes = int(os.environ.get("MODRINTH_CURATED_MAX_THIN_AXES", "0"))
min_height = int(os.environ.get("MODRINTH_CURATED_MIN_HEIGHT", "8"))
min_horizontal = int(os.environ.get("MODRINTH_CURATED_MIN_HORIZONTAL", "8"))


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def project_name(row: dict) -> str:
    tags = row.get("tags") or []
    if isinstance(tags, list):
        for tag in tags:
            text = str(tag)
            if text.startswith("modrinth") or text in {"structure_mod", "decoration", "worldgen", "adventure"}:
                continue
            if text:
                return text
    page = str(row.get("source_page") or "")
    if page.rstrip("/").split("/")[-1]:
        return page.rstrip("/").split("/")[-1]
    title = str(row.get("title") or "")
    return title.split(" data ", 1)[0] or "unknown"


def reject_reason(row: dict, current_counts: Counter[str]) -> str | None:
    labels = {str(item) for item in row.get("labels") or []}
    geom = row.get("geometry_v2") or {}
    dims = [int(v) for v in geom.get("bbox_shape") or row.get("bbox_shape") or [0, 0, 0]]
    title = str(row.get("title") or "")
    non_air = int(row.get("non_air") or 0)
    if row.get("body_decision") != "whole_clean" or row.get("body_tier") != "strict":
        return "not_strict"
    if labels & exclude_labels:
        return "excluded_label"
    if not (non_air_min <= non_air <= non_air_max):
        return "non_air_range"
    if len(dims) != 3:
        return "bad_dims"
    if int(geom.get("thin_axis_count") or 0) > max_thin_axes:
        return "too_thin_or_short"
    if int(dims[1]) < min_height or min(int(dims[0]), int(dims[2])) < min_horizontal:
        return "too_thin_or_short"
    if bad_terms.search(title):
        return "assembly_or_infra_title"
    project = project_name(row)
    cap = project_caps.get(project, project_limit_default)
    if current_counts[project] >= cap:
        return "project_cap"
    return None


rows = list(read_jsonl(src))
rows.sort(
    key=lambda row: (
        float(row.get("body_score") or 0.0),
        int(row.get("non_air") or 0),
        str(row.get("title") or ""),
    ),
    reverse=True,
)
kept = []
rejects: Counter[str] = Counter()
project_counts: Counter[str] = Counter()
for row in rows:
    project = project_name(row)
    reason = reject_reason(row, project_counts)
    if reason:
        rejects[reason] += 1
        continue
    kept.append(row)
    project_counts[project] += 1

out.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in kept), encoding="utf-8")
report = {
    "config": {
        "bad_terms": bad_terms.pattern,
        "exclude_labels": sorted(exclude_labels),
        "non_air_min": non_air_min,
        "non_air_max": non_air_max,
        "max_thin_axes": max_thin_axes,
        "min_height": min_height,
        "min_horizontal": min_horizontal,
        "project_caps": dict(sorted(project_caps.items())),
        "project_limit_default": project_limit_default,
    },
    "input_rows": len(rows),
    "kept_rows": len(kept),
    "project_counts": dict(sorted(project_counts.items())),
    "rejects": dict(sorted(rejects.items())),
    "kept_titles": [row.get("title") for row in kept[:120]],
    "output_manifest": str(out),
}
report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps({"input_rows": len(rows), "kept_rows": len(kept), "project_counts": report["project_counts"], "rejects": report["rejects"]}, ensure_ascii=False, sort_keys=True))
PY
}

export_curated() {
  ensure_runtime
  if [ ! -f "$CURATED_MANIFEST" ]; then
    curate_manifest
  fi
  log "export curated Modrinth structure patches"
  rm -rf "$CURATED_EXP"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.export_patches \
    --dataset-dir "$PRE" \
    --source-manifest "$CURATED_MANIFEST" \
    --output-dir "$CURATED_EXP" \
    --patch-size 64 \
    --workers "${WORKERS:-12}" \
    --include-label building \
    --exclude-label redstone \
    --exclude-label sculpture \
    --exclude-label vehicle \
    --exclude-label natural \
    --exclude-label tree_or_vegetation \
    --exclude-label pixel_art \
    --exclude-label flat_art_or_map \
    --include-body-tier strict \
    --min-body-score "${MODRINTH_CURATED_MIN_BODY_SCORE:-80}" \
    --max-source-max-dim "${MODRINTH_CURATED_MAX_SOURCE_DIM:-512}" \
    --patches-per-large "${MODRINTH_CURATED_PATCHES_PER_LARGE:-1}" \
    --large-crop-strategy body_grid \
    --min-fill "${MODRINTH_CURATED_MIN_FILL:-0.004}" \
    --min-patch-non-air "${MODRINTH_CURATED_MIN_PATCH_NON_AIR:-768}" \
    --dedupe block
  log "validate curated Modrinth patches"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.validate_patches "$CURATED_EXP" --workers "${WORKERS:-12}"
  log "render curated Modrinth preview"
  PYTHONPATH="$REPO" "$PY" -m mc_preprocess.preview_patches "$CURATED_EXP" --count 36 --seed 20260529 --panel 280
}

summarize() {
  ensure_runtime
  "$PY" - <<'PY'
from pathlib import Path
import json

paths = {
    "extract": "/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529/modrinth_structure_mods_extract_20260529.json",
    "import": "/home/ubuntu/mc_build_data/preprocessed/modrinth_structure_mods_20260529_v1/reports/summary.json",
    "audit": "/home/ubuntu/mc_build_data/audits/modrinth_structure_mods_20260529_v1_p64/reports/summary.json",
    "export": "/home/ubuntu/mc_build_data/exports/patch64_modrinth_structure_mods_highconf_20260529_v1/reports/summary.json",
    "validation": "/home/ubuntu/mc_build_data/exports/patch64_modrinth_structure_mods_highconf_20260529_v1/reports/export_validation.json",
    "curated_filter": "/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529/modrinth_structure_mods_curated_filter_20260529.json",
    "curated_export": "/home/ubuntu/mc_build_data/exports/patch64_modrinth_structure_mods_curated_20260529_v1/reports/summary.json",
    "curated_validation": "/home/ubuntu/mc_build_data/exports/patch64_modrinth_structure_mods_curated_20260529_v1/reports/export_validation.json",
}
out = {}
for key, value in paths.items():
    p = Path(value)
    out[key] = json.loads(p.read_text()) if p.exists() else {"missing": True, "path": value}
summary = Path("/home/ubuntu/mc_build_data/reports/dataset_hunt_20260529/modrinth_structure_mods_quality_summary.json")
summary.write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, sort_keys=True))
PY
}

cmd="${1:-all}"
case "$cmd" in
  discover_extract) discover_extract ;;
  import_audit) import_audit ;;
  export_highconf) export_highconf ;;
  curate_manifest) curate_manifest ;;
  export_curated) export_curated ;;
  summarize) summarize ;;
  all)
    discover_extract
    import_audit
    export_highconf
    export_curated
    summarize
    ;;
  *)
    cat <<'USAGE'
usage: run_modrinth_structure_mods_20260529.sh [all|discover_extract|import_audit|export_highconf|curate_manifest|export_curated|summarize]

Environment:
  MODRINTH_MAX_PROJECTS=24
  MODRINTH_LICENSE_GROUPS=preferred_open
  MODRINTH_MAX_JAR_MB=90
  MODRINTH_CURATED_PROJECT_CAPS='Project=8,Other=12'
USAGE
    exit 2
    ;;
esac
