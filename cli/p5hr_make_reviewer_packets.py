from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import zipfile
from pathlib import Path


SAFE_ID = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_reviewer_id(value: str) -> str:
    cleaned = SAFE_ID.sub("_", value.strip())
    cleaned = cleaned.strip("._-")
    if not cleaned:
        raise ValueError("reviewer id cannot be empty after sanitization")
    return cleaned


def read_template(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    required = {"pair_id", "preferred", "rater", "notes"}
    missing = required - set(fields)
    if missing:
        raise ValueError(f"template missing columns: {sorted(missing)}")
    return fields, rows


def write_reviewer_votes(template: Path, out_csv: Path, reviewer_id: str) -> int:
    fields, rows = read_template(template)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            row = dict(row)
            row["rater"] = reviewer_id
            row["preferred"] = row.get("preferred", "")
            writer.writerow(row)
    return len(rows)


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def make_zip(src_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in src_dir.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(src_dir).as_posix())


def assert_packet_blind(zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
    forbidden = [name for name in names if "blind_key" in name or name.endswith("summary.json") or "COORDINATOR" in name]
    if forbidden:
        raise ValueError(f"reviewer packet contains forbidden files: {forbidden}")


def parse_reviewers(args: argparse.Namespace) -> list[str]:
    reviewers = []
    reviewers.extend(args.reviewer or [])
    if args.reviewers_file:
        reviewers.extend(line.strip() for line in args.reviewers_file.read_text(encoding="utf-8").splitlines())
    result = []
    seen = set()
    for item in reviewers:
        if not item or item.strip().startswith("#"):
            continue
        rid = safe_reviewer_id(item)
        if rid in seen:
            continue
        seen.add(rid)
        result.append(rid)
    if not result:
        raise ValueError("provide at least one reviewer id")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create per-reviewer P5-HR blind preference packets with prefilled rater ids.")
    parser.add_argument("--reviewer-bundle-dir", type=Path, default=Path("reports/p5hr_blind_pref_bundle/reviewer"))
    parser.add_argument("--template", type=Path, default=Path("reports/p5hr_blind_pref_bundle/reviewer/votes_template.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/p5hr_blind_pref_reviewer_packets"))
    parser.add_argument("--reviewer", action="append", help="Reviewer id. May be passed multiple times.")
    parser.add_argument("--reviewers-file", type=Path)
    args = parser.parse_args(argv)

    reviewers = parse_reviewers(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    packets = []
    for reviewer_id in reviewers:
        work_dir = args.out_dir / reviewer_id
        copy_tree(args.reviewer_bundle_dir, work_dir)
        vote_name = f"votes_{reviewer_id}.csv"
        row_count = write_reviewer_votes(args.template, work_dir / vote_name, reviewer_id)
        template_path = work_dir / "votes_template.csv"
        if template_path.exists():
            template_path.unlink()
        readme = work_dir / "README_REVIEWER.md"
        if readme.exists():
            readme.write_text(
                readme.read_text(encoding="utf-8").replace("votes_template.csv", vote_name),
                encoding="utf-8",
            )
        zip_path = args.out_dir / f"p5hr_blind_pref_reviewer_{reviewer_id}.zip"
        make_zip(work_dir, zip_path)
        assert_packet_blind(zip_path)
        packets.append({"reviewer": reviewer_id, "zip": str(zip_path), "votes_csv": str(work_dir / vote_name), "pairs": row_count})

    summary = {"packet_count": len(packets), "packets": packets}
    (args.out_dir / "packet_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"packet_count": len(packets), "reviewers": reviewers}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
