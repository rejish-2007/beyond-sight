#!/usr/bin/env python3
"""
02_validate_dataset.py
-----------------------
Validates a prepared YOLO-format dataset directory.

Checks performed:
  1. Images are readable (Pillow can open them).
  2. Every image has a corresponding label file (or is recorded as empty-label).
  3. Label syntax: exactly 5 fields per line.
  4. Class IDs are within [0, NC-1].
  5. Bounding-box coordinates are in (0, 1] and width/height > 0.
  6. Reports class imbalance across train/val/test splits.
  7. Identifies exact duplicates by SHA-256 of image content.
  8. Writes a machine-readable quality report to reports/validation_report.json.

Usage:
    python scripts/02_validate_dataset.py \
        --dataset_dir /content/beyond_sight_dataset \
        --nc 7

Exit codes:
    0 — no critical errors found
    1 — critical errors found (training should not proceed)
"""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    from PIL import Image, UnidentifiedImageError
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

NC_DEFAULT = 7
SPLITS = ("train", "val", "test")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_split(
    dataset_dir: Path,
    split: str,
    nc: int,
    report: dict,
) -> bool:
    """Validate one split. Returns True if no critical errors found."""
    img_dir = dataset_dir / "images" / split
    lbl_dir = dataset_dir / "labels" / split
    ok = True

    if not img_dir.exists():
        print(f"  [ERROR] images/{split} directory not found: {img_dir}")
        report["critical_errors"].append(f"Missing images/{split} directory")
        return False

    image_files = sorted(
        p for p in img_dir.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    )
    total_images = len(image_files)
    print(f"\n  Split: {split} | Images found: {total_images}")

    split_report = {
        "split": split,
        "total_images": total_images,
        "readable_images": 0,
        "unreadable_images": [],
        "missing_label_files": [],
        "empty_label_files": [],
        "malformed_label_lines": [],
        "out_of_range_class_ids": [],
        "invalid_bbox_lines": [],
        "exact_duplicates": [],
        "per_class_instances": {str(i): 0 for i in range(nc)},
        "critical_errors": [],
    }

    # Duplicate detection
    seen_hashes: dict[str, str] = {}

    if not HAS_PIL:
        print("  [WARNING] Pillow (PIL) is not installed; image verification skipped. Install with: pip install Pillow")

    for img_path in image_files:
        # 1. Readability
        if HAS_PIL:
            try:
                with Image.open(img_path) as im:
                    im.verify()
                split_report["readable_images"] += 1
            except Exception as e:
                split_report["unreadable_images"].append(
                    {"file": img_path.name, "error": str(e)}
                )
                ok = False
                continue

        # 2. Duplicate detection
        digest = sha256(img_path)
        if digest in seen_hashes:
            split_report["exact_duplicates"].append(
                {"file": img_path.name, "duplicate_of": seen_hashes[digest]}
            )
        else:
            seen_hashes[digest] = img_path.name

        # 3. Label file presence
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        if not lbl_path.exists():
            split_report["missing_label_files"].append(img_path.name)
            continue

        # 4. Label file content
        lines = [ln.strip() for ln in lbl_path.read_text().splitlines() if ln.strip()]
        if not lines:
            split_report["empty_label_files"].append(img_path.name)
            continue

        for lineno, line in enumerate(lines, 1):
            parts = line.split()
            if len(parts) != 5:
                split_report["malformed_label_lines"].append(
                    {"file": lbl_path.name, "line": lineno, "content": line}
                )
                ok = False
                continue

            try:
                cls_id = int(parts[0])
                xc, yc, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            except ValueError:
                split_report["malformed_label_lines"].append(
                    {"file": lbl_path.name, "line": lineno, "content": line}
                )
                ok = False
                continue

            # Class ID range
            if cls_id < 0 or cls_id >= nc:
                split_report["out_of_range_class_ids"].append(
                    {"file": lbl_path.name, "line": lineno, "class_id": cls_id}
                )
                ok = False
                continue

            # Bounding box validity
            bbox_ok = (
                0.0 < xc <= 1.0
                and 0.0 < yc <= 1.0
                and 0.0 < w <= 1.0
                and 0.0 < h <= 1.0
            )
            if not bbox_ok:
                split_report["invalid_bbox_lines"].append(
                    {"file": lbl_path.name, "line": lineno,
                     "values": [xc, yc, w, h]}
                )
                ok = False
                continue

            split_report["per_class_instances"][str(cls_id)] += 1

    # Critical threshold: if >5% of images are unreadable, fail
    if total_images > 0:
        unreadable_pct = len(split_report["unreadable_images"]) / total_images
        if unreadable_pct > 0.05:
            msg = f"{split}: {unreadable_pct:.1%} images unreadable (>{5}% threshold)"
            split_report["critical_errors"].append(msg)
            report["critical_errors"].append(msg)
            ok = False

    print(f"    Readable: {split_report['readable_images']}/{total_images}")
    print(f"    Missing labels: {len(split_report['missing_label_files'])}")
    print(f"    Empty labels: {len(split_report['empty_label_files'])}")
    print(f"    Malformed lines: {len(split_report['malformed_label_lines'])}")
    print(f"    Invalid bbox: {len(split_report['invalid_bbox_lines'])}")
    print(f"    Exact duplicates: {len(split_report['exact_duplicates'])}")
    print("    Per-class instances:")
    for cid, cnt in split_report["per_class_instances"].items():
        print(f"      class {cid}: {cnt}")

    report["splits"][split] = split_report
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--nc", type=int, default=NC_DEFAULT)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    report = {
        "dataset_dir": str(dataset_dir),
        "nc": args.nc,
        "critical_errors": [],
        "splits": {},
    }

    print(f"\n=== Beyond Sight Dataset Validator ===")
    print(f"Dataset: {dataset_dir}")
    print(f"NC     : {args.nc}")

    # Check dataset.yaml
    yaml_path = dataset_dir / "dataset.yaml"
    if not yaml_path.exists():
        print(f"\n  [CRITICAL] dataset.yaml not found at {yaml_path}")
        report["critical_errors"].append("dataset.yaml missing")
    else:
        print(f"  dataset.yaml: FOUND")

    all_ok = True
    for split in SPLITS:
        ok = validate_split(dataset_dir, split, args.nc, report)
        if not ok:
            all_ok = False

    # Write report
    reports_dir = dataset_dir / "reports"
    reports_dir.mkdir(exist_ok=True)
    report_path = reports_dir / "validation_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\n  Report written to: {report_path}")

    if report["critical_errors"]:
        print("\n=== CRITICAL ERRORS — DO NOT TRAIN ===")
        for err in report["critical_errors"]:
            print(f"  ✗ {err}")
        sys.exit(1)
    elif not all_ok:
        print("\n=== VALIDATION WARNINGS — Review before training ===")
        sys.exit(1)
    else:
        print("\n=== VALIDATION PASSED — Dataset ready for training ===")
        sys.exit(0)


if __name__ == "__main__":
    main()
