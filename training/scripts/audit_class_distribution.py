#!/usr/bin/env python3
"""
audit_class_distribution.py
----------------------------
Audits per-class instance distribution across YOLO label splits for Beyond Sight.

This script is complementary to 02_validate_dataset.py (which validates image
readability, label syntax, bbox ranges, and duplicates). It focuses exclusively
on distribution analysis:
  - Per-class instance counts across train/val/test splits.
  - Class imbalance factor (max_count / min_count).
  - Zero-instance class detection.

Modes:
  - **Full mode**: When --labels_dir is provided (or the default path exists),
    scans all label files and produces a full distribution report.
  - **Config-only mode**: When no labels directory is available, validates only
    the YAML config class definitions.

Outputs:
  - training/reports/class_distribution_report.json
  - training/reports/class_distribution_report.md

Usage:
    python training/scripts/audit_class_distribution.py [--labels_dir /path/to/labels]
    python training/scripts/audit_class_distribution.py  # auto-detect or config-only

Exit codes:
    0 — always (this is an audit, not a gate)
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

# ── Canonical class definitions ─────────────────────────────────────────────────
CANONICAL_NC = 7
CANONICAL_CLASSES = {
    0: "person",
    1: "chair",
    2: "table",
    3: "bottle",
    4: "backpack",
    5: "car",
    6: "bicycle",
}
SPLITS = ("train", "val", "test")


def _parse_simple_yaml(path: Path) -> dict:
    """
    Minimal YAML parser for Beyond Sight dataset YAML files.
    Returns a dict with nc (int) and names (dict[int,str]).
    """
    result: dict = {"names": {}}
    in_names = False
    with open(path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.split("#")[0].strip()
            if not line:
                continue
            if line == "names:":
                in_names = True
                continue
            if in_names:
                if ":" in line:
                    parts = line.split(":", 1)
                    try:
                        idx = int(parts[0].strip())
                        result["names"][idx] = parts[1].strip().strip('"').strip("'")
                        continue
                    except ValueError:
                        in_names = False
            if ":" in line:
                key, _, value = line.partition(":")
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key == "nc":
                    try:
                        result["nc"] = int(value)
                    except ValueError:
                        result["nc"] = value
                else:
                    result[key] = value
    return result


def count_labels_in_split(labels_dir: Path, split: str) -> Counter:
    """Count per-class instances from all label files in a split directory."""
    split_dir = labels_dir / split
    counter: Counter = Counter()

    if not split_dir.exists():
        return counter

    for label_file in sorted(split_dir.iterdir()):
        if label_file.suffix.lower() != ".txt":
            continue
        try:
            text = label_file.read_text(encoding="utf-8")
        except Exception:
            continue
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 1:
                try:
                    cls_id = int(parts[0])
                    counter[cls_id] += 1
                except ValueError:
                    pass  # skip malformed lines (02_validate_dataset.py handles this)

    return counter


def audit_full(labels_dir: Path, repo_root: Path) -> dict:
    """Run full distribution audit across all splits."""
    report: dict = {
        "mode": "full",
        "labels_dir": str(labels_dir),
        "canonical_classes": {str(k): v for k, v in CANONICAL_CLASSES.items()},
        "splits": {},
        "totals": {str(cid): 0 for cid in range(CANONICAL_NC)},
        "total_instances": 0,
        "zero_instance_classes": [],
        "imbalance_factor": None,
        "warnings": [],
    }

    for split in SPLITS:
        counter = count_labels_in_split(labels_dir, split)
        split_data = {
            "split": split,
            "total_instances": sum(counter.values()),
            "per_class": {},
            "label_files": len(list((labels_dir / split).glob("*.txt")))
            if (labels_dir / split).exists()
            else 0,
        }
        for cid in range(CANONICAL_NC):
            count = counter.get(cid, 0)
            split_data["per_class"][str(cid)] = {
                "name": CANONICAL_CLASSES[cid],
                "count": count,
            }
            report["totals"][str(cid)] += count
        report["splits"][split] = split_data
        report["total_instances"] += split_data["total_instances"]

    # Compute imbalance factor and zero-instance classes
    total_counts = [report["totals"][str(cid)] for cid in range(CANONICAL_NC)]
    non_zero = [c for c in total_counts if c > 0]

    for cid in range(CANONICAL_NC):
        if report["totals"][str(cid)] == 0:
            report["zero_instance_classes"].append(
                {"class_id": cid, "name": CANONICAL_CLASSES[cid]}
            )
            report["warnings"].append(
                f"Class {cid} ({CANONICAL_CLASSES[cid]}) has ZERO instances across all splits"
            )

    if len(non_zero) >= 2:
        report["imbalance_factor"] = round(max(non_zero) / min(non_zero), 2)
    elif len(non_zero) == 1:
        report["imbalance_factor"] = float("inf")
    else:
        report["imbalance_factor"] = None

    return report


def audit_config_only(repo_root: Path) -> dict:
    """Config-only mode: validate YAML class definitions only."""
    report: dict = {
        "mode": "config-only",
        "reason": "No labels directory found; validating YAML configs only.",
        "yaml_checks": [],
        "warnings": [],
    }

    yaml_paths = [
        repo_root / "data" / "dataset.yaml",
        repo_root / "data" / "smoke_dataset.yaml",
        repo_root / "training" / "beyond_sight_dataset" / "dataset.yaml",
        repo_root / "training" / "beyond_sight_dataset" / "smoke_dataset.yaml",
    ]

    for yp in yaml_paths:
        rel = str(yp.relative_to(repo_root))
        if not yp.exists():
            report["yaml_checks"].append({"file": rel, "status": "MISSING"})
            report["warnings"].append(f"{rel} not found")
            continue

        parsed = _parse_simple_yaml(yp)
        errors = []

        if parsed.get("nc") != CANONICAL_NC:
            errors.append(f"nc={parsed.get('nc')}, expected {CANONICAL_NC}")

        names = parsed.get("names", {})
        for cid, cname in CANONICAL_CLASSES.items():
            if names.get(cid) != cname:
                errors.append(f"class {cid}: got '{names.get(cid)}', expected '{cname}'")

        if errors:
            report["yaml_checks"].append({"file": rel, "status": "FAIL", "errors": errors})
            report["warnings"].extend(f"{rel}: {e}" for e in errors)
        else:
            report["yaml_checks"].append({"file": rel, "status": "PASS"})

    return report


def generate_markdown(report: dict) -> str:
    """Generate a markdown report from the audit data."""
    lines: list[str] = [
        "# Beyond Sight — Class Distribution Audit Report",
        "",
    ]

    if report["mode"] == "config-only":
        lines.extend([
            "> [!NOTE]",
            "> Running in **config-only mode** — no labels directory was found.",
            "> This validates YAML class definitions only.",
            "",
            "## YAML Configuration Checks",
            "",
            "| File | Status |",
            "|:-----|:------:|",
        ])
        for check in report.get("yaml_checks", []):
            status = check["status"]
            symbol = "✅" if status == "PASS" else ("❌" if status == "FAIL" else "⚠️")
            lines.append(f"| `{check['file']}` | {symbol} {status} |")

        if report.get("warnings"):
            lines.extend(["", "### Warnings", ""])
            for w in report["warnings"]:
                lines.append(f"- ⚠️ {w}")

        return "\n".join(lines) + "\n"

    # Full mode
    lines.extend([
        f"- **Labels directory**: `{report['labels_dir']}`",
        f"- **Total instances**: {report['total_instances']:,}",
        f"- **Imbalance factor**: {report['imbalance_factor']}",
        "",
    ])

    if report.get("zero_instance_classes"):
        lines.extend([
            "> [!WARNING]",
            "> The following classes have **zero instances**:",
        ])
        for z in report["zero_instance_classes"]:
            lines.append(f"> - Class {z['class_id']}: {z['name']}")
        lines.append("")

    # Per-split tables
    for split in SPLITS:
        split_data = report["splits"].get(split)
        if not split_data:
            continue
        lines.extend([
            f"## Split: `{split}`",
            "",
            f"- Label files: {split_data['label_files']}",
            f"- Total instances: {split_data['total_instances']:,}",
            "",
            "| Class ID | Name | Count |",
            "|:--------:|:-----|------:|",
        ])
        for cid_str, info in split_data["per_class"].items():
            lines.append(f"| {cid_str} | {info['name']} | {info['count']:,} |")
        lines.append("")

    # Grand totals
    lines.extend([
        "## Grand Totals",
        "",
        "| Class ID | Name | Total Count |",
        "|:--------:|:-----|------------:|",
    ])
    for cid in range(CANONICAL_NC):
        total = report["totals"][str(cid)]
        lines.append(f"| {cid} | {CANONICAL_CLASSES[cid]} | {total:,} |")

    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Audit per-class instance distribution across YOLO label splits "
            "for Beyond Sight."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--labels_dir",
        type=str,
        default=None,
        help=(
            "Path to the YOLO labels directory (must contain train/val/test subdirs). "
            "If not provided, checks training/beyond_sight_dataset/labels; "
            "if that doesn't exist, runs in config-only mode."
        ),
    )
    parser.add_argument(
        "--repo_root",
        type=str,
        default=None,
        help=(
            "Path to the repository root. "
            "Defaults to auto-detected root (2 parents up from this script)."
        ),
    )
    args = parser.parse_args()

    # Resolve repo root
    if args.repo_root:
        repo_root = Path(args.repo_root).resolve()
    else:
        repo_root = Path(__file__).resolve().parents[2]

    print("=" * 78)
    print("     BEYOND SIGHT — CLASS DISTRIBUTION AUDIT")
    print("=" * 78)
    print(f"  Repo root: {repo_root}")

    # Determine labels directory
    labels_dir: Path | None = None
    if args.labels_dir:
        labels_dir = Path(args.labels_dir).resolve()
        if not labels_dir.exists():
            print(f"  ⚠ Provided --labels_dir does not exist: {labels_dir}")
            labels_dir = None
    else:
        default_labels = repo_root / "training" / "beyond_sight_dataset" / "labels"
        if default_labels.exists():
            labels_dir = default_labels

    # Run audit
    if labels_dir is not None:
        print(f"  Mode: FULL (labels_dir={labels_dir})")
        report = audit_full(labels_dir, repo_root)
    else:
        print("  Mode: CONFIG-ONLY (no labels directory available)")
        report = audit_config_only(repo_root)

    # Print summary
    print("")
    if report["mode"] == "full":
        print(f"  Total instances: {report['total_instances']:,}")
        print(f"  Imbalance factor: {report['imbalance_factor']}")
        print("")
        print("  Per-class totals:")
        for cid in range(CANONICAL_NC):
            total = report["totals"][str(cid)]
            flag = " ⚠ ZERO" if total == 0 else ""
            print(f"    {cid} ({CANONICAL_CLASSES[cid]:>10s}): {total:>8,}{flag}")
        print("")
        for split in SPLITS:
            sd = report["splits"].get(split, {})
            print(f"  {split:>5s}: {sd.get('total_instances', 0):>8,} instances in {sd.get('label_files', 0)} files")
    else:
        print("  YAML config checks:")
        for check in report.get("yaml_checks", []):
            symbol = "✓" if check["status"] == "PASS" else "✗"
            print(f"    {symbol} {check['file']}: {check['status']}")

    if report.get("warnings"):
        print("")
        print("  Warnings:")
        for w in report["warnings"]:
            print(f"    ⚠ {w}")

    # Write reports
    reports_dir = repo_root / "training" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    json_path = reports_dir / "class_distribution_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_path = reports_dir / "class_distribution_report.md"
    md_path.write_text(generate_markdown(report), encoding="utf-8")

    print("")
    print("=" * 78)
    print(f"  Reports written:")
    print(f"    JSON: {json_path}")
    print(f"    MD:   {md_path}")
    print("=" * 78)

    # Always exit 0 — this is an audit, not a gate
    sys.exit(0)


if __name__ == "__main__":
    main()
