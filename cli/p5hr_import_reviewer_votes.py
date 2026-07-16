from __future__ import annotations

import argparse
import csv
import json
import shutil
import zipfile
from pathlib import Path


REQUIRED_COLUMNS = {"pair_id", "preferred", "rater", "notes"}
VALID_PREFERENCES = {"a", "b", "tie"}


def read_key_pairs(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    with path.open("r", encoding="utf-8", newline="") as fh:
        return {row["pair_id"] for row in csv.DictReader(fh) if row.get("pair_id")}


def validate_vote_csv(path: Path, key_pairs: set[str] | None, allow_incomplete: bool) -> dict[str, object]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = set(reader.fieldnames or [])
        missing = sorted(REQUIRED_COLUMNS - fields)
        rows = [dict(row) for row in reader]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    seen: set[str] = set()
    duplicate_pairs: list[str] = []
    unknown_pairs: list[str] = []
    missing_preferred: list[str] = []
    invalid_preferred: list[str] = []
    missing_rater: list[str] = []
    for row in rows:
        pair_id = row.get("pair_id", "").strip()
        preferred = row.get("preferred", "").strip().lower()
        rater = row.get("rater", "").strip()
        if pair_id in seen:
            duplicate_pairs.append(pair_id)
        seen.add(pair_id)
        if key_pairs is not None and pair_id not in key_pairs:
            unknown_pairs.append(pair_id)
        if not preferred:
            missing_preferred.append(pair_id)
        elif preferred not in VALID_PREFERENCES:
            invalid_preferred.append(pair_id)
        if not rater:
            missing_rater.append(pair_id)
    missing_pairs = sorted(key_pairs - seen) if key_pairs is not None else []
    blockers = {
        "duplicate_pairs": sorted(set(duplicate_pairs)),
        "unknown_pairs": sorted(set(unknown_pairs)),
        "missing_pairs": missing_pairs,
        "missing_preferred": sorted(set(missing_preferred)),
        "invalid_preferred": sorted(set(invalid_preferred)),
        "missing_rater": sorted(set(missing_rater)),
    }
    hard_blockers = {
        "duplicate_pairs": blockers["duplicate_pairs"],
        "unknown_pairs": blockers["unknown_pairs"],
        "invalid_preferred": blockers["invalid_preferred"],
        "missing_rater": blockers["missing_rater"],
    }
    incomplete_blockers = {
        "missing_pairs": blockers["missing_pairs"],
        "missing_preferred": blockers["missing_preferred"],
    }
    if any(hard_blockers.values()):
        raise ValueError(f"{path} has invalid vote rows: {hard_blockers}")
    if not allow_incomplete and any(incomplete_blockers.values()):
        raise ValueError(f"{path} is incomplete: {incomplete_blockers}")
    raters = sorted({row.get("rater", "").strip() for row in rows if row.get("rater", "").strip()})
    return {
        "rows": len(rows),
        "raters": raters,
        "complete": not any(incomplete_blockers.values()),
        "missing_pairs": len(missing_pairs),
        "missing_preferred": len(missing_preferred),
    }


def safe_output_name(name: str) -> str:
    base = Path(name).name
    if not base.endswith(".csv"):
        raise ValueError(f"vote file must be csv: {name}")
    if base in {"blind_key.csv", "summary.csv"}:
        raise ValueError(f"forbidden vote file name: {base}")
    return base


def extract_vote_csv_from_zip(path: Path, work_dir: Path) -> Path:
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        forbidden = [name for name in names if "blind_key" in name or name.endswith("summary.json") or "COORDINATOR" in name]
        if forbidden:
            raise ValueError(f"{path} contains coordinator-only files: {forbidden}")
        vote_names = [name for name in names if Path(name).name.startswith("votes_") and name.endswith(".csv")]
        if len(vote_names) != 1:
            raise ValueError(f"{path} must contain exactly one votes_*.csv, found {vote_names}")
        vote_name = vote_names[0]
        out = work_dir / safe_output_name(vote_name)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(zf.read(vote_name))
        return out


def import_one(
    path: Path,
    out_dir: Path,
    overwrite: bool,
    work_dir: Path,
    key_pairs: set[str] | None,
    allow_incomplete: bool,
) -> dict[str, object]:
    if path.suffix.lower() == ".zip":
        source_csv = extract_vote_csv_from_zip(path, work_dir)
    elif path.suffix.lower() == ".csv":
        source_csv = path
    else:
        raise ValueError(f"unsupported input type: {path}")
    stats = validate_vote_csv(source_csv, key_pairs, allow_incomplete)
    out_name = safe_output_name(source_csv.name)
    dest = out_dir / out_name
    if dest.exists() and not overwrite:
        raise FileExistsError(f"destination exists: {dest}")
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_csv, dest)
    return {
        "input": str(path),
        "imported": str(dest),
        "rows": stats["rows"],
        "raters": stats["raters"],
        "complete": stats["complete"],
        "missing_pairs": stats["missing_pairs"],
        "missing_preferred": stats["missing_preferred"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Safely import returned P5-HR reviewer vote CSVs or reviewer zip packets.")
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("reports/p5hr_blind_pref/reviewer_votes"))
    parser.add_argument("--work-dir", type=Path, default=Path("reports/p5hr_blind_pref/import_work"))
    parser.add_argument("--key", type=Path, default=Path("reports/p5hr_blind_pref/blind_key.csv"))
    parser.add_argument("--no-key-check", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--summary-out", type=Path, default=Path("reports/p5hr_blind_pref/import_summary.json"))
    args = parser.parse_args(argv)

    if args.work_dir.exists():
        shutil.rmtree(args.work_dir)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    key_pairs = None if args.no_key_check else read_key_pairs(args.key)
    imports = [
        import_one(path, args.out_dir, args.overwrite, args.work_dir, key_pairs, args.allow_incomplete)
        for path in args.inputs
    ]
    payload = {
        "count": len(imports),
        "imports": imports,
        "out_dir": str(args.out_dir),
        "key_checked": key_pairs is not None,
        "allow_incomplete": bool(args.allow_incomplete),
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"count": len(imports), "out_dir": str(args.out_dir)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
