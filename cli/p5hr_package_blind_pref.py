from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path


REVIEWER_README = """# P5-HR Blind Preference Review

Open `review.html` in a browser and compare each A/B pair without using any external key.

Fill `votes_template.csv`:

- `preferred`: use `A`, `B`, or `tie`
- `rater`: use a stable reviewer id
- `notes`: optional short note

Return only the completed CSV. Do not edit `pair_id`.
"""


COORDINATOR_README = """# P5-HR Blind Preference Coordination

Keep this bundle private. It contains `blind_key.csv`, which maps A/B labels to methods.

Recommended flow:

1. Send reviewers only `p5hr_blind_pref_reviewer.zip`.
2. Put returned CSV files under `reports/p5hr_blind_pref/reviewer_votes/`.
3. Check collection status:

```bash
PYTHONPATH=. python3 -m cli.p5hr_vote_status \
  --key reports/p5hr_blind_pref/blind_key.csv \
  --votes-dir reports/p5hr_blind_pref/reviewer_votes \
  --min-raters 1 \
  --out-json reports/p5hr_blind_pref/vote_status.json \
  --out-md reports/p5hr_blind_pref/vote_status.md
```

4. Finalize and regenerate gates:

```bash
PYTHONPATH=. python3 -m cli.p5hr_finalize_multi_preference \
  --key reports/p5hr_blind_pref/blind_key.csv \
  --votes-dir reports/p5hr_blind_pref/reviewer_votes \
  --aggregate-out reports/p5hr_blind_pref/votes_aggregate.csv \
  --collection-out reports/p5hr_blind_pref/vote_collection.json \
  --pref-out reports/p5hr_pref_eval.json \
  --threshold 0.60 \
  --min-raters 1 \
  --gate-md reports/p5hr_gate_report.md \
  --gate-json reports/p5hr_gate_report.json
```

P6 training remains blocked until the regenerated gate report passes and `cli.p6_release_guard` returns exit code 0.
"""


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def make_zip(src_dir: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in src_dir.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(src_dir).as_posix())


def assert_no_key(zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        readme_text = zf.read("README_REVIEWER.md").decode("utf-8") if "README_REVIEWER.md" in names else ""
    forbidden = {name for name in names if "blind_key" in name or name.endswith("summary.json")}
    if "blind_key" in readme_text or "coordinator" in readme_text.lower():
        forbidden.add("README_REVIEWER.md mentions coordinator-only material")
    if forbidden:
        raise ValueError(f"reviewer bundle contains coordinator-only files: {sorted(forbidden)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package P5-HR blind preference materials for reviewers/coordinator.")
    parser.add_argument("--blind-dir", type=Path, default=Path("reports/p5hr_blind_pref"))
    parser.add_argument("--ours-dir", type=Path, default=Path("reports/p5hr_learning_generate_plot"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("reports/p5hr_proc_pref_views"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/p5hr_blind_pref_bundle"))
    args = parser.parse_args(argv)

    reviewer_dir = args.out_dir / "reviewer"
    coordinator_dir = args.out_dir / "coordinator"
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    reviewer_dir.mkdir(parents=True, exist_ok=True)
    coordinator_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(args.blind_dir / "review.html", reviewer_dir / "review.html")
    shutil.copy2(args.blind_dir / "votes_template.csv", reviewer_dir / "votes_template.csv")
    (reviewer_dir / "README_REVIEWER.md").write_text(REVIEWER_README, encoding="utf-8")
    copy_tree(args.ours_dir, reviewer_dir / "reports" / "p5hr_learning_generate_plot")
    copy_tree(args.baseline_dir, reviewer_dir / "reports" / "p5hr_proc_pref_views")

    shutil.copy2(args.blind_dir / "review.html", coordinator_dir / "review.html")
    shutil.copy2(args.blind_dir / "votes_template.csv", coordinator_dir / "votes_template.csv")
    shutil.copy2(args.blind_dir / "blind_key.csv", coordinator_dir / "blind_key.csv")
    shutil.copy2(args.blind_dir / "summary.json", coordinator_dir / "summary.json")
    (coordinator_dir / "README_COORDINATOR.md").write_text(COORDINATOR_README, encoding="utf-8")
    copy_tree(args.ours_dir, coordinator_dir / "reports" / "p5hr_learning_generate_plot")
    copy_tree(args.baseline_dir, coordinator_dir / "reports" / "p5hr_proc_pref_views")

    reviewer_zip = args.out_dir / "p5hr_blind_pref_reviewer.zip"
    coordinator_zip = args.out_dir / "p5hr_blind_pref_coordinator.zip"
    make_zip(reviewer_dir, reviewer_zip)
    make_zip(coordinator_dir, coordinator_zip)
    assert_no_key(reviewer_zip)
    payload = {
        "reviewer_zip": str(reviewer_zip),
        "coordinator_zip": str(coordinator_zip),
        "reviewer_contains_key": False,
        "review_html": str(reviewer_dir / "review.html"),
        "votes_template": str(reviewer_dir / "votes_template.csv"),
        "reviewer_readme": str(reviewer_dir / "README_REVIEWER.md"),
        "coordinator_readme": str(coordinator_dir / "README_COORDINATOR.md"),
    }
    (args.out_dir / "bundle_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
