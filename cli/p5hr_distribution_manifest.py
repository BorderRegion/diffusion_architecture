from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_zip(path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
    has_key = any("blind_key" in name for name in names)
    has_summary = any(name.endswith("summary.json") for name in names)
    has_coordinator_readme = any(name == "README_COORDINATOR.md" for name in names)
    has_reviewer_readme = any(name == "README_REVIEWER.md" for name in names)
    ours_png_count = sum(1 for name in names if name.startswith("reports/p5hr_learning_generate_plot/") and name.endswith(".png"))
    baseline_png_count = sum(1 for name in names if name.startswith("reports/p5hr_proc_pref_views/") and name.endswith(".png"))
    vote_csvs = sorted(name for name in names if Path(name).name.startswith("votes_") and name.endswith(".csv"))
    role = "coordinator" if has_key or has_coordinator_readme else "reviewer"
    reviewer_safe = role == "reviewer" and not has_key and not has_summary and not has_coordinator_readme
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "file_count": len(names),
        "role": role,
        "reviewer_safe": reviewer_safe,
        "has_blind_key": has_key,
        "has_summary_json": has_summary,
        "has_reviewer_readme": has_reviewer_readme,
        "has_coordinator_readme": has_coordinator_readme,
        "ours_png_count": ours_png_count,
        "baseline_png_count": baseline_png_count,
        "vote_csvs": vote_csvs,
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# P5-HR Distribution Manifest",
        "",
        f"- Package count: `{payload['package_count']}`",
        f"- Reviewer-safe packages: `{payload['reviewer_safe_count']}`",
        f"- Coordinator packages: `{payload['coordinator_count']}`",
        f"- Pass: `{'YES' if payload['pass'] else 'NO'}`",
        "",
        "| Role | Reviewer Safe | File | SHA256 | Files | Ours PNG | Baseline PNG |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for item in payload["packages"]:
        lines.append(
            f"| {item['role']} | {'YES' if item['reviewer_safe'] else 'NO'} | `{item['path']}` | `{item['sha256']}` | {item['file_count']} | {item['ours_png_count']} | {item['baseline_png_count']} |"
        )
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create SHA256 manifest for P5-HR blind preference distribution packages.")
    parser.add_argument("--zip", action="append", type=Path, dest="zips")
    parser.add_argument("--glob", action="append")
    parser.add_argument("--out-json", type=Path, default=Path("reports/p5hr_distribution_manifest.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/p5hr_distribution_manifest.md"))
    args = parser.parse_args(argv)

    paths = list(args.zips or [])
    patterns = args.glob if args.glob is not None else ([] if args.zips else [
        "reports/p5hr_blind_pref_bundle/*.zip",
        "reports/p5hr_blind_pref_reviewer_packets_sample/*.zip",
    ])
    for pattern in patterns:
        if not pattern:
            continue
        paths.extend(sorted(Path(".").glob(pattern)))
    unique = []
    seen = set()
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    packages = [inspect_zip(path) for path in unique]
    reviewer_safe_count = sum(1 for item in packages if item["reviewer_safe"])
    coordinator_count = sum(1 for item in packages if item["role"] == "coordinator")
    payload = {
        "package_count": len(packages),
        "reviewer_safe_count": reviewer_safe_count,
        "coordinator_count": coordinator_count,
        "pass": bool(packages and coordinator_count >= 1 and reviewer_safe_count >= 1),
        "packages": packages,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(args.out_md, payload)
    print(json.dumps({"pass": payload["pass"], "package_count": len(packages)}, sort_keys=True))
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
