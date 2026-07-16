from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


UNKNOWN_LICENSES = {"", "missing", "unknown", "none", "null", "unverified"}
EXCLUDED_MARKERS = {"all rights reserved", "non-commercial", "noncommercial", "no derivatives", "proprietary"}


def classify_license(value: str) -> tuple[str, str]:
    normalized = (value or "").strip()
    lowered = normalized.lower()
    if lowered in UNKNOWN_LICENSES:
        return "unverified", "license missing or unknown in source metadata"
    if any(marker in lowered for marker in EXCLUDED_MARKERS):
        return "excluded", f"license marker is not acceptable for formal training: {normalized}"
    return "verified", f"explicit license string in source metadata: {normalized}"


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def manifest_license_summary(path: Path) -> dict[str, Any]:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    by_class: Counter[str] = Counter()
    by_license: Counter[str] = Counter()
    split_by_class: dict[str, Counter[str]] = {}
    verified_samples = []
    for sample in manifest.get("samples", []):
        license_value = str(sample.get("metadata", {}).get("license", "missing") or "missing")
        license_class, _evidence = classify_license(license_value)
        split = str(sample.get("metadata", {}).get("split", "unknown"))
        by_class[license_class] += 1
        by_license[license_value] += 1
        split_by_class.setdefault(split, Counter())[license_class] += 1
        if license_class == "verified":
            verified_samples.append(sample)
    return {
        "manifest": str(path),
        "total_samples": len(manifest.get("samples", [])),
        "split_counts": manifest.get("splits", {}),
        "license_class_counts": dict(sorted(by_class.items())),
        "license_counts": dict(sorted(by_license.items())),
        "split_by_license_class": {split: dict(sorted(counter.items())) for split, counter in sorted(split_by_class.items())},
        "verified_samples": len(verified_samples),
        "verified_split_counts": Counter(str(row.get("metadata", {}).get("split", "unknown")) for row in verified_samples),
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    manifest = payload["manifest"]
    required = payload["required"]
    verified_split = manifest["verified_split_counts"]
    lines = [
        "# P5-H License Triage",
        "",
        f"- Ledger rows: `{payload['ledger']['rows']}`",
        f"- Ledger class counts: `{payload['ledger']['class_counts']}`",
        f"- Manifest: `{manifest['manifest']}`",
        f"- Manifest samples: `{manifest['total_samples']}`",
        f"- Manifest license class counts: `{manifest['license_class_counts']}`",
        f"- Manifest split by license class: `{manifest['split_by_license_class']}`",
        "",
        "## Verified-Only Gate",
        "",
        f"- Required train/val/test: `{required}`",
        f"- Verified train/val/test: `{dict(sorted(verified_split.items()))}`",
        f"- Gate 6: `{'PASS' if payload['gate6']['pass'] else 'FAIL'}`",
        "",
        "## Conclusion",
        "",
    ]
    if payload["gate6"]["pass"]:
        lines.append("The verified-only subset can support the configured P5-H formal split.")
    else:
        lines.extend(
            [
                "The current P5-H manifest is license-conditional. It has no verified samples in the formal train/val/test split.",
                "P6 training must remain blocked until a verified-license subset is imported or the dataset licenses are resolved by source-level evidence.",
            ]
        )
    lines.extend(["", "## Class Rules", ""])
    for item in payload["classification_rules"]:
        lines.append(f"- {item}")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tri-classify P5-H license ledger and quantify verified-only split support.")
    parser.add_argument("--ledger", type=Path, default=Path("reports/license_ledger.csv"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-ledger", type=Path, default=Path("reports/license_ledger.csv"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/p5h_license_triage.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/p5h_license_triage.md"))
    parser.add_argument("--required-train", type=int, default=300)
    parser.add_argument("--required-val", type=int, default=50)
    parser.add_argument("--required-test", type=int, default=50)
    args = parser.parse_args(argv)

    rows = read_csv(args.ledger)
    class_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    triaged: list[dict[str, Any]] = []
    for row in rows:
        license_value = row.get("license") or row.get("license_group") or "missing"
        license_class, evidence = classify_license(license_value)
        class_counts[license_class] += 1
        license_counts[license_value] += 1
        item = dict(row)
        item["p5h_license_class"] = license_class
        item["p5h_license_evidence"] = evidence
        if license_class == "unverified" and not item.get("notes"):
            item["notes"] = "not allowed in formal training until license is resolved"
        if license_class == "excluded":
            item["notes"] = "excluded from formal training"
        triaged.append(item)
    write_csv(args.out_ledger, triaged)

    manifest = manifest_license_summary(args.manifest)
    verified_split = Counter(manifest["verified_split_counts"])
    required = {"train": int(args.required_train), "val": int(args.required_val), "test": int(args.required_test)}
    gate6_pass = all(int(verified_split.get(split, 0)) >= count for split, count in required.items())
    payload = {
        "ledger": {
            "path": str(args.out_ledger),
            "rows": len(rows),
            "class_counts": dict(sorted(class_counts.items())),
            "license_counts": dict(sorted(license_counts.items())),
        },
        "manifest": {**manifest, "verified_split_counts": dict(sorted(verified_split.items()))},
        "required": required,
        "gate6": {
            "pass": bool(gate6_pass),
            "reason": "verified subset satisfies configured split" if gate6_pass else "verified subset is below configured split requirements",
        },
        "classification_rules": [
            "verified: explicit non-empty license string present in source metadata",
            "unverified: missing/unknown/null license metadata",
            "excluded: explicit incompatible marker such as all-rights-reserved, non-commercial, no-derivatives, or proprietary",
        ],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(args.out_md, payload)
    print(json.dumps({"gate6_pass": gate6_pass, "verified": payload["manifest"]["verified_split_counts"], "out": str(args.out_md)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
