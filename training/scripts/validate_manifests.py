#!/usr/bin/env python3
"""
validate_manifests.py
---------------------
Validates YAML dataset configurations and manifest consistency for Beyond Sight.

This script is complementary to 02_validate_dataset.py (which validates images,
labels, bboxes, class IDs, and duplicates). It focuses exclusively on:
  1. YAML structural correctness (nc=7, canonical class names/order).
  2. Manifest file path references (would they resolve at runtime?).
  3. Cross-location consistency (data/ vs training/beyond_sight_dataset/).
  4. No train/val/test path overlap in dataset.yaml.

Outputs:
  - training/reports/manifest_validation_report.json

Usage:
    python training/scripts/validate_manifests.py [--repo_root /path/to/repo]

Exit codes:
    0 — all checks pass
    1 — one or more checks failed
"""

import argparse
import json
import sys
from pathlib import Path

# ── Canonical definitions ───────────────────────────────────────────────────────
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


def _parse_simple_yaml(path: Path) -> dict:
    """
    Minimal YAML-like parser for Beyond Sight dataset YAML files.

    Handles the flat key-value and nested ``names:`` block used in our configs
    without requiring PyYAML as a dependency.  Returns a dict with keys:
      path, train, val, test, nc, names (dict[int,str]), version, source, license
    """
    result: dict = {"names": {}}
    in_names = False
    with open(path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.split("#")[0].strip()  # strip comments
            if not line:
                continue

            # Detect start of ``names:`` block
            if line == "names:":
                in_names = True
                continue

            if in_names:
                # Names entries look like "  0: person"
                if ":" in line:
                    parts = line.split(":", 1)
                    try:
                        idx = int(parts[0].strip())
                        result["names"][idx] = parts[1].strip().strip('"').strip("'")
                        continue
                    except ValueError:
                        in_names = False  # end of names block, fall through

            # Top-level key: value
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


def check_yaml_structure(parsed: dict, yaml_path: Path) -> list[str]:
    """Verify nc=7 and canonical class names in correct order."""
    errors: list[str] = []

    # nc check
    nc = parsed.get("nc")
    if nc != CANONICAL_NC:
        errors.append(f"{yaml_path.name}: nc={nc}, expected {CANONICAL_NC}")

    # Class names check
    names = parsed.get("names", {})
    if len(names) != CANONICAL_NC:
        errors.append(
            f"{yaml_path.name}: found {len(names)} class names, expected {CANONICAL_NC}"
        )
    for cid, cname in CANONICAL_CLASSES.items():
        actual = names.get(cid)
        if actual != cname:
            errors.append(
                f"{yaml_path.name}: class {cid} = '{actual}', expected '{cname}'"
            )
    return errors


def check_manifest_references(parsed: dict, yaml_path: Path) -> list[str]:
    """
    Verify that referenced manifest files would exist at runtime.

    Manifest references are paths like ``manifests/smoke_manifest.txt`` that
    appear in the train/val/test fields of smoke_dataset.yaml.  We check
    whether a corresponding file exists relative to the dataset root used
    locally (training/beyond_sight_dataset/).
    """
    warnings: list[str] = []
    for split_key in ("train", "val", "test"):
        ref = parsed.get(split_key, "")
        if not ref:
            continue
        # Only flag manifest-style paths (not plain images/xxx paths)
        if "manifest" in ref.lower():
            # In the local layout, the dataset root is
            # training/beyond_sight_dataset/ — check there.
            local_root = yaml_path.parent
            # If this yaml is under data/, resolve against
            # training/beyond_sight_dataset/ instead.
            if local_root.name == "data":
                local_root = local_root.parent / "training" / "beyond_sight_dataset"
            manifest_path = local_root / ref
            if not manifest_path.exists():
                warnings.append(
                    f"{yaml_path.name}: manifest reference '{ref}' not found locally "
                    f"(expected at {manifest_path}).  This is normal before running "
                    f"01_prepare_coco_subset.py which creates it at Colab runtime."
                )
    return warnings


def check_cross_location_consistency(
    data_parsed: dict,
    training_parsed: dict,
    data_path: Path,
    training_path: Path,
) -> list[str]:
    """Verify data/ and training/beyond_sight_dataset/ YAMLs have consistent class definitions."""
    errors: list[str] = []

    # nc
    if data_parsed.get("nc") != training_parsed.get("nc"):
        errors.append(
            f"nc mismatch: {data_path.name} has nc={data_parsed.get('nc')}, "
            f"{training_path.name} has nc={training_parsed.get('nc')}"
        )

    # Class names
    data_names = data_parsed.get("names", {})
    training_names = training_parsed.get("names", {})
    all_ids = set(data_names.keys()) | set(training_names.keys())
    for cid in sorted(all_ids):
        d_name = data_names.get(cid)
        t_name = training_names.get(cid)
        if d_name != t_name:
            errors.append(
                f"Class {cid} name mismatch: {data_path.name} has '{d_name}', "
                f"{training_path.name} has '{t_name}'"
            )

    return errors


def check_no_split_overlap(parsed: dict, yaml_path: Path) -> list[str]:
    """Verify no train/val/test path overlap in dataset.yaml."""
    errors: list[str] = []
    paths = {}
    for split_key in ("train", "val", "test"):
        ref = parsed.get(split_key, "")
        if ref:
            # Normalize path for comparison
            normalized = ref.replace("\\", "/").strip("/")
            paths[split_key] = normalized

    seen: dict[str, str] = {}
    for split_key, p in paths.items():
        if p in seen:
            errors.append(
                f"{yaml_path.name}: split overlap — '{split_key}' and '{seen[p]}' "
                f"both point to '{p}'"
            )
        else:
            seen[p] = split_key

    return errors


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate Beyond Sight YAML dataset configs and manifest consistency.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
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

    if args.repo_root:
        repo_root = Path(args.repo_root).resolve()
    else:
        repo_root = Path(__file__).resolve().parents[2]

    print("=" * 78)
    print("     BEYOND SIGHT — MANIFEST & YAML VALIDATION")
    print("=" * 78)
    print(f"  Repo root: {repo_root}")

    # ── Locate YAML files ───────────────────────────────────────────────────
    yaml_files = {
        "data/dataset.yaml": repo_root / "data" / "dataset.yaml",
        "data/smoke_dataset.yaml": repo_root / "data" / "smoke_dataset.yaml",
        "training/beyond_sight_dataset/dataset.yaml": (
            repo_root / "training" / "beyond_sight_dataset" / "dataset.yaml"
        ),
        "training/beyond_sight_dataset/smoke_dataset.yaml": (
            repo_root / "training" / "beyond_sight_dataset" / "smoke_dataset.yaml"
        ),
    }

    report: dict = {
        "repo_root": str(repo_root),
        "files_checked": [],
        "checks": [],
        "errors": [],
        "warnings": [],
        "overall_pass": True,
    }

    all_errors: list[str] = []
    all_warnings: list[str] = []

    # ── 1. File existence ───────────────────────────────────────────────────
    print("\n--- Check 1: YAML file existence ---")
    parsed_yamls: dict[str, dict] = {}
    for label, path in yaml_files.items():
        exists = path.exists()
        status = "FOUND" if exists else "MISSING"
        symbol = "✓" if exists else "✗"
        print(f"  {symbol} {label}: {status}")
        report["files_checked"].append({"file": label, "exists": exists})
        if exists:
            parsed_yamls[label] = _parse_simple_yaml(path)
        else:
            all_errors.append(f"Missing file: {label}")

    # ── 2. YAML structure (nc=7, class names) ───────────────────────────────
    print("\n--- Check 2: YAML structure (nc=7, canonical classes) ---")
    for label, path in yaml_files.items():
        if label not in parsed_yamls:
            continue
        errs = check_yaml_structure(parsed_yamls[label], path)
        if errs:
            for e in errs:
                print(f"  ✗ {e}")
            all_errors.extend(errs)
        else:
            print(f"  ✓ {label}: nc=7, all 7 classes correct")
    report["checks"].append(
        {"name": "yaml_structure", "errors": len([e for e in all_errors if "nc=" in e or "class" in e.lower()])}
    )

    # ── 3. Manifest references ──────────────────────────────────────────────
    print("\n--- Check 3: Manifest file references ---")
    for label, path in yaml_files.items():
        if label not in parsed_yamls:
            continue
        warns = check_manifest_references(parsed_yamls[label], path)
        if warns:
            for w in warns:
                print(f"  ⚠ {w}")
            all_warnings.extend(warns)
        else:
            print(f"  ✓ {label}: all references OK (or no manifest refs)")
    report["checks"].append(
        {"name": "manifest_references", "warnings": len(all_warnings)}
    )

    # ── 4. Cross-location consistency (data/ vs training/) ──────────────────
    print("\n--- Check 4: Cross-location consistency ---")

    # dataset.yaml: data/ vs training/beyond_sight_dataset/
    d_ds = "data/dataset.yaml"
    t_ds = "training/beyond_sight_dataset/dataset.yaml"
    if d_ds in parsed_yamls and t_ds in parsed_yamls:
        errs = check_cross_location_consistency(
            parsed_yamls[d_ds], parsed_yamls[t_ds],
            yaml_files[d_ds], yaml_files[t_ds],
        )
        if errs:
            for e in errs:
                print(f"  ✗ {e}")
            all_errors.extend(errs)
        else:
            print(f"  ✓ dataset.yaml: data/ and training/ copies are consistent")
    else:
        msg = "Cannot cross-check dataset.yaml — one or both copies missing"
        print(f"  ⚠ {msg}")
        all_warnings.append(msg)

    # smoke_dataset.yaml: data/ vs training/beyond_sight_dataset/
    d_sd = "data/smoke_dataset.yaml"
    t_sd = "training/beyond_sight_dataset/smoke_dataset.yaml"
    if d_sd in parsed_yamls and t_sd in parsed_yamls:
        errs = check_cross_location_consistency(
            parsed_yamls[d_sd], parsed_yamls[t_sd],
            yaml_files[d_sd], yaml_files[t_sd],
        )
        if errs:
            for e in errs:
                print(f"  ✗ {e}")
            all_errors.extend(errs)
        else:
            print(f"  ✓ smoke_dataset.yaml: data/ and training/ copies are consistent")
    else:
        msg = "Cannot cross-check smoke_dataset.yaml — one or both copies missing"
        print(f"  ⚠ {msg}")
        all_warnings.append(msg)

    report["checks"].append(
        {"name": "cross_location_consistency", "errors": len(errs) if 'errs' in dir() else 0}
    )

    # ── 5. No split overlap ─────────────────────────────────────────────────
    print("\n--- Check 5: No train/val/test path overlap ---")
    for label, path in yaml_files.items():
        if label not in parsed_yamls:
            continue
        errs = check_no_split_overlap(parsed_yamls[label], path)
        if errs:
            for e in errs:
                print(f"  ✗ {e}")
            all_errors.extend(errs)
        else:
            print(f"  ✓ {label}: no split overlap")
    report["checks"].append(
        {"name": "no_split_overlap", "errors": 0}
    )

    # ── Summary ─────────────────────────────────────────────────────────────
    report["errors"] = all_errors
    report["warnings"] = all_warnings
    report["overall_pass"] = len(all_errors) == 0

    # Write JSON report
    reports_dir = repo_root / "training" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "manifest_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    if all_errors:
        print(f"  RESULT: FAIL — {len(all_errors)} error(s), {len(all_warnings)} warning(s)")
        for e in all_errors:
            print(f"    ✗ {e}")
    else:
        print(f"  RESULT: PASS — 0 errors, {len(all_warnings)} warning(s)")
    if all_warnings:
        for w in all_warnings:
            print(f"    ⚠ {w}")
    print(f"  Report: {report_path}")
    print("=" * 78)

    sys.exit(1 if all_errors else 0)


if __name__ == "__main__":
    main()
