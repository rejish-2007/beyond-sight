#!/usr/bin/env python3
"""
evaluate_model.py
-----------------
Enhanced model evaluator for Beyond Sight with quality-gate integration.

This script complements 04_evaluate.py by:
  - Loading and checking quality gates from quality_gates.yaml
  - Generating both JSON and Markdown evaluation reports
  - Per-class AP analysis with class-level pass/fail
  - Model metadata collection (size, parameter count, architecture)
  - Latency benchmarking on sample images
  - Feeding results into the human-review approval workflow

This script does NOT duplicate 04_evaluate.py's core logic.
Instead, it orchestrates a comprehensive evaluation pass that includes
quality-gate checking, which 04_evaluate.py does not support.

Exit codes:
    0 = all critical quality gates passed
    1 = one or more critical quality gates failed
    2 = evaluation could not run (missing model/dataset/dependencies)

Usage:
    python training/scripts/evaluate_model.py \\
        --model /content/beyond_sight_runs/beyond_sight_yolo11n_v1/weights/best.pt \\
        --dataset-yaml /content/beyond_sight_dataset/dataset.yaml \\
        --quality-gates training/configs/quality_gates.yaml \\
        --output-dir /content/beyond_sight_runs/beyond_sight_yolo11n_v1/evaluation \\
        --split test

    python training/scripts/evaluate_model.py \\
        --model best.pt \\
        --dataset-yaml dataset.yaml \\
        --dry-run
"""

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

# Canonical class list — single source of truth
CLASS_NAMES = ["person", "chair", "table", "bottle", "backpack", "car", "bicycle"]
NC = 7


# ── YAML Loader (minimal, no PyYAML hard dependency) ─────────────────────────

def load_yaml_file(path: Path) -> dict:
    """Load a YAML file. Uses PyYAML if available, else a minimal parser."""
    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except ImportError:
        return _minimal_yaml_parse(path)


def _minimal_yaml_parse(path: Path) -> dict:
    """Minimal YAML parser for simple key-value and nested structures."""
    result = {}
    stack = [(result, -1)]  # (dict, indent_level)

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        indent = len(line) - len(line.lstrip())

        # Pop stack to find parent
        while len(stack) > 1 and indent <= stack[-1][1]:
            stack.pop()

        if ":" in stripped:
            key, _, val = stripped.partition(":")
            key = key.strip()
            val = val.strip()

            if val == "" or val.startswith("#"):
                # Nested dict or list follows
                new_dict = {}
                stack[-1][0][key] = new_dict
                stack.append((new_dict, indent))
            elif stripped.startswith("- "):
                # List item within current parent
                parent = stack[-1][0]
                if not isinstance(parent, list):
                    # Convert parent's last key to list
                    pass
            else:
                # Scalar value
                val = val.split("#")[0].strip()
                # Remove quotes
                if (val.startswith('"') and val.endswith('"')) or \
                   (val.startswith("'") and val.endswith("'")):
                    val = val[1:-1]
                elif val.lower() == "true":
                    val = True
                elif val.lower() == "false":
                    val = False
                elif val.replace(".", "", 1).replace("-", "", 1).isdigit():
                    val = float(val) if "." in val else int(val)
                stack[-1][0][key] = val

    return result


# ── Quality Gate Evaluator ───────────────────────────────────────────────────

def evaluate_gate(gate: dict, metrics: dict) -> dict:
    """
    Evaluate a single quality gate against collected metrics.
    Returns a dict with: name, description, severity, metric, condition,
    threshold, actual_value, passed, reason.
    """
    name = gate.get("name", "unnamed")
    description = gate.get("description", "")
    severity = gate.get("severity", "warning")
    metric_key = gate.get("metric", "")
    condition = gate.get("condition", "")
    threshold = gate.get("threshold", None)

    actual = metrics.get(metric_key, "NOT_AVAILABLE")

    result = {
        "name": name,
        "description": description,
        "severity": severity,
        "metric": metric_key,
        "condition": condition,
        "threshold": threshold,
        "actual_value": actual,
        "passed": False,
        "reason": "",
    }

    if actual == "NOT_AVAILABLE":
        result["reason"] = f"Metric '{metric_key}' not available"
        result["passed"] = False
        return result

    try:
        if condition == "gte":
            result["passed"] = float(actual) >= float(threshold)
            result["reason"] = f"{actual} {'≥' if result['passed'] else '<'} {threshold}"
        elif condition == "lte":
            result["passed"] = float(actual) <= float(threshold)
            result["reason"] = f"{actual} {'≤' if result['passed'] else '>'} {threshold}"
        elif condition == "equals_zero":
            result["passed"] = float(actual) == 0
            result["reason"] = f"{actual} {'==' if result['passed'] else '!='} 0"
        elif condition == "equals_true":
            result["passed"] = bool(actual) is True
            result["reason"] = f"{actual} is {'True' if result['passed'] else 'not True'}"
        elif condition == "negative":
            result["passed"] = float(actual) < 0
            result["reason"] = f"{actual} is {'negative' if result['passed'] else 'non-negative'}"
        else:
            result["reason"] = f"Unknown condition: {condition}"
            result["passed"] = False
    except (ValueError, TypeError) as e:
        result["reason"] = f"Error evaluating gate: {e}"
        result["passed"] = False

    return result


def sha256_file(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


# ── Markdown Report Generator ───────────────────────────────────────────────

def generate_markdown_report(eval_data: dict, output_path: Path):
    """Generate a comprehensive evaluation markdown report."""
    lines = [
        "# Beyond Sight — Model Evaluation Report",
        "",
        f"- **Timestamp**: `{eval_data['timestamp']}`",
        f"- **Model**: `{eval_data['model_path']}`",
        f"- **Dataset**: `{eval_data['dataset_yaml']}`",
        f"- **Split**: `{eval_data['split']}`",
        f"- **Overall Result**: **{eval_data['overall_result']}**",
        "",
    ]

    # Model metadata
    meta = eval_data.get("model_metadata", {})
    if meta:
        lines.extend([
            "## Model Metadata",
            "",
            f"| Property | Value |",
            f"|:---|:---|",
            f"| File size | {meta.get('size_mb', 'N/A')} MB |",
            f"| SHA-256 | `{meta.get('sha256', 'N/A')[:16]}...` |",
            f"| Architecture | {meta.get('architecture', 'N/A')} |",
            "",
        ])

    # Core metrics
    metrics = eval_data.get("metrics", {})
    if metrics:
        lines.extend([
            "## Core Metrics",
            "",
            "| Metric | Value |",
            "|:---|:---|",
            f"| Precision (mean) | {metrics.get('precision_mean', 'N/A')} |",
            f"| Recall (mean) | {metrics.get('recall_mean', 'N/A')} |",
            f"| mAP@0.50 | {metrics.get('map50', 'N/A')} |",
            f"| mAP@0.50:0.95 | {metrics.get('map50_95', 'N/A')} |",
            "",
        ])

    # Per-class metrics
    per_class = eval_data.get("per_class_metrics", [])
    if per_class:
        lines.extend([
            "## Per-Class AP@0.50",
            "",
            "| Class ID | Class Name | AP@0.50 | Status |",
            "|:---:|:---|:---:|:---:|",
        ])
        for cls in per_class:
            ap = cls.get("ap50", "N/A")
            if isinstance(ap, (int, float)):
                status = "✅" if ap >= 0.20 else "⚠️"
                ap_str = f"{ap:.4f}"
            else:
                status = "❓"
                ap_str = str(ap)
            lines.append(
                f"| {cls['class_id']} | {cls['class_name']} | {ap_str} | {status} |"
            )
        lines.append("")

    # Quality gate results
    gate_results = eval_data.get("quality_gate_results", [])
    if gate_results:
        lines.extend([
            "## Quality Gate Results",
            "",
            "| Gate | Severity | Metric | Threshold | Actual | Result |",
            "|:---|:---:|:---|:---:|:---:|:---:|",
        ])
        for g in gate_results:
            icon = "✅" if g["passed"] else ("❌" if g["severity"] == "critical" else "⚠️")
            thresh = g.get("threshold", "—")
            actual = g.get("actual_value", "—")
            if isinstance(actual, float):
                actual = f"{actual:.4f}"
            lines.append(
                f"| {g['name']} | {g['severity']} | {g['metric']} | {thresh} | {actual} | {icon} |"
            )
        lines.append("")

        critical_failed = [g for g in gate_results if not g["passed"] and g["severity"] == "critical"]
        warning_failed = [g for g in gate_results if not g["passed"] and g["severity"] == "warning"]

        if critical_failed:
            lines.extend([
                "> [!CAUTION]",
                f"> **{len(critical_failed)} critical gate(s) FAILED.** Model is NOT ready for deployment.",
                "",
            ])
        elif warning_failed:
            lines.extend([
                "> [!WARNING]",
                f"> All critical gates passed but {len(warning_failed)} warning gate(s) failed. Review before deployment.",
                "",
            ])
        else:
            lines.extend([
                "> [!TIP]",
                "> All quality gates passed. Model is a candidate for deployment pending human review.",
                "",
            ])

    # Latency
    latency = eval_data.get("latency_benchmark", {})
    if latency and latency.get("status") != "skipped":
        lines.extend([
            "## Latency Benchmark",
            "",
            f"| Property | Value |",
            f"|:---|:---|",
            f"| Images tested | {latency.get('n_images', 'N/A')} |",
            f"| Avg latency | {latency.get('avg_latency_ms', 'N/A')} ms |",
            f"| Min latency | {latency.get('min_latency_ms', 'N/A')} ms |",
            f"| Max latency | {latency.get('max_latency_ms', 'N/A')} ms |",
            f"| Device | {latency.get('device', 'N/A')} |",
            "",
        ])

    # Limitations
    lines.extend([
        "## Limitations",
        "",
        "> [!IMPORTANT]",
        "> - Metrics are calculated on the provided dataset split only.",
        "> - Real-world performance depends on lighting, camera angle, scene complexity, and occlusion.",
        "> - A high mAP does **NOT** imply safety for independent navigation.",
        "> - Per-class metrics on small datasets may not generalize.",
        "",
    ])

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Beyond Sight — Enhanced Model Evaluation with Quality Gates",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exit codes:
  0  All critical quality gates passed
  1  One or more critical quality gates failed
  2  Evaluation could not run (missing dependencies, model, or dataset)

Examples:
  # Full evaluation with quality gates:
  python training/scripts/evaluate_model.py \\
      --model best.pt --dataset-yaml dataset.yaml \\
      --quality-gates training/configs/quality_gates.yaml

  # Dry run (validate inputs without running inference):
  python training/scripts/evaluate_model.py \\
      --model best.pt --dataset-yaml dataset.yaml --dry-run
        """
    )
    parser.add_argument(
        "--model", required=True,
        help="Path to trained model checkpoint (e.g. best.pt)"
    )
    parser.add_argument(
        "--dataset-yaml", required=True,
        help="Path to dataset.yaml for evaluation"
    )
    parser.add_argument(
        "--quality-gates", default=None,
        help="Path to quality_gates.yaml (optional; skips gate checks if not provided)"
    )
    parser.add_argument(
        "--gate-section", default="full_training",
        choices=["smoke_test", "full_training", "tflite_export"],
        help="Which section of quality_gates.yaml to evaluate against (default: full_training)"
    )
    parser.add_argument(
        "--split", default="test", choices=["val", "test"],
        help="Dataset split to evaluate on (default: test)"
    )
    parser.add_argument(
        "--conf", type=float, default=0.25,
        help="Confidence threshold (default: 0.25)"
    )
    parser.add_argument(
        "--iou", type=float, default=0.5,
        help="IoU threshold for mAP calculation (default: 0.5)"
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Directory for evaluation reports (default: <model_dir>/../evaluation)"
    )
    parser.add_argument(
        "--benchmark-images", type=int, default=10,
        help="Number of images for latency benchmarking (default: 10, 0 to skip)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate inputs and configuration without running evaluation"
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    dataset_yaml_path = Path(args.dataset_yaml)

    print("=" * 70)
    print("    BEYOND SIGHT — ENHANCED MODEL EVALUATION")
    print("=" * 70)
    print(f"  Model:         {model_path}")
    print(f"  Dataset:       {dataset_yaml_path}")
    print(f"  Split:         {args.split}")
    print(f"  Quality gates: {args.quality_gates or 'none'}")
    print(f"  Gate section:  {args.gate_section}")
    print(f"  Dry run:       {args.dry_run}")
    print()

    # ── Input validation ────────────────────────────────────────────────
    if not model_path.exists():
        print(f"[ERROR] Model file not found: {model_path}")
        sys.exit(2)

    if not dataset_yaml_path.exists():
        print(f"[ERROR] Dataset YAML not found: {dataset_yaml_path}")
        sys.exit(2)

    # Load quality gates if provided
    gates_config = None
    gates_list = []
    if args.quality_gates:
        gates_path = Path(args.quality_gates)
        if not gates_path.exists():
            print(f"[ERROR] Quality gates file not found: {gates_path}")
            sys.exit(2)
        gates_config = load_yaml_file(gates_path)
        section = gates_config.get(args.gate_section, {})
        gates_list = section.get("gates", [])
        if isinstance(gates_list, dict):
            gates_list = []
        print(f"  Loaded {len(gates_list)} quality gates from '{args.gate_section}' section")

    # Set output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = model_path.parent.parent / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Model metadata ──────────────────────────────────────────────────
    model_size_mb = round(model_path.stat().st_size / 1_048_576, 2)
    model_hash = sha256_file(model_path)
    model_metadata = {
        "size_mb": model_size_mb,
        "sha256": model_hash,
        "architecture": "YOLO11n",
    }
    print(f"  Model size: {model_size_mb} MB")
    print(f"  Model hash: {model_hash[:16]}...")

    if args.dry_run:
        print("\n  --dry-run specified. Skipping model inference.")
        print("  Input validation passed. Ready for evaluation.")
        eval_data = {
            "timestamp": datetime.now().isoformat(),
            "mode": "dry_run",
            "model_path": str(model_path),
            "dataset_yaml": str(dataset_yaml_path),
            "split": args.split,
            "model_metadata": model_metadata,
            "overall_result": "DRY_RUN — NOT EVALUATED",
        }
        report_json = output_dir / "evaluation_report.json"
        report_json.write_text(json.dumps(eval_data, indent=2), encoding="utf-8")
        print(f"  Dry-run report saved: {report_json}")
        sys.exit(0)

    # ── Load model and run validation ───────────────────────────────────
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics is not installed. Run: pip install ultralytics>=8.3.0")
        sys.exit(2)

    try:
        import torch
        device_info = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    except ImportError:
        device_info = "unknown"

    print(f"\n  Loading model...")
    model = YOLO(str(model_path))

    print(f"  Running model.val() on '{args.split}' split...")
    metrics = model.val(
        data=str(dataset_yaml_path),
        split=args.split,
        conf=args.conf,
        iou=args.iou,
        verbose=True,
    )

    # ── Extract metrics ─────────────────────────────────────────────────
    box = metrics.box
    precision_mean = float(box.mp)
    recall_mean = float(box.mr)
    map50 = float(box.map50)
    map50_95 = float(box.map)

    # Per-class AP extraction with safe fallback
    per_class_ap50 = []
    per_class_ap = []
    try:
        if hasattr(box, "ap50") and box.ap50 is not None:
            per_class_ap50 = box.ap50.tolist()
        if hasattr(box, "ap") and box.ap is not None:
            per_class_ap = box.ap.tolist()
    except Exception:
        pass

    # Build per-class metrics list
    per_class_metrics = []
    for cid in range(NC):
        entry = {
            "class_id": cid,
            "class_name": CLASS_NAMES[cid],
            "ap50": per_class_ap50[cid] if cid < len(per_class_ap50) else "NOT_VERIFIED",
            "ap50_95": per_class_ap[cid] if cid < len(per_class_ap) else "NOT_VERIFIED",
        }
        per_class_metrics.append(entry)

    # Count classes with detections (AP50 > 0 means at least some detections)
    classes_with_detections = sum(
        1 for m in per_class_metrics
        if isinstance(m["ap50"], (int, float)) and m["ap50"] > 0
    )

    core_metrics = {
        "precision_mean": round(precision_mean, 4),
        "recall_mean": round(recall_mean, 4),
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "model_size_mb": model_size_mb,
        "classes_with_detections": classes_with_detections,
    }

    print(f"\n  === Core Metrics ===")
    print(f"  Precision (mean) : {precision_mean:.4f}")
    print(f"  Recall (mean)    : {recall_mean:.4f}")
    print(f"  mAP@0.50         : {map50:.4f}")
    print(f"  mAP@0.50:0.95    : {map50_95:.4f}")
    print(f"  Model size       : {model_size_mb:.2f} MB")
    print(f"  Classes detected : {classes_with_detections}/{NC}")

    # Per-class display
    print(f"\n  === Per-Class AP@0.50 ===")
    for m in per_class_metrics:
        ap = m["ap50"]
        ap_str = f"{ap:.4f}" if isinstance(ap, (int, float)) else ap
        print(f"    {m['class_id']} ({m['class_name']:>8}): {ap_str}")

    # ── Latency benchmark ───────────────────────────────────────────────
    latency_data = {"status": "skipped"}
    if args.benchmark_images > 0:
        print(f"\n  === Latency Benchmark ({args.benchmark_images} images) ===")
        try:
            # Find sample images from the dataset
            ds_config = load_yaml_file(dataset_yaml_path)
            ds_path = Path(ds_config.get("path", ""))
            split_subdir = ds_config.get(args.split, f"images/{args.split}")
            img_dir = ds_path / split_subdir

            if img_dir.exists():
                img_files = sorted([
                    p for p in img_dir.iterdir()
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                ])[:args.benchmark_images]

                if img_files:
                    latencies = []
                    for img_path in img_files:
                        t0 = time.perf_counter()
                        model(str(img_path), imgsz=640, conf=args.conf, verbose=False)
                        lat_ms = (time.perf_counter() - t0) * 1000.0
                        latencies.append(lat_ms)

                    latency_data = {
                        "status": "completed",
                        "n_images": len(latencies),
                        "avg_latency_ms": round(sum(latencies) / len(latencies), 2),
                        "min_latency_ms": round(min(latencies), 2),
                        "max_latency_ms": round(max(latencies), 2),
                        "device": device_info,
                    }
                    print(f"    Avg: {latency_data['avg_latency_ms']:.2f} ms")
                    print(f"    Min: {latency_data['min_latency_ms']:.2f} ms")
                    print(f"    Max: {latency_data['max_latency_ms']:.2f} ms")
                else:
                    latency_data["status"] = "no_images_found"
                    print(f"    [SKIP] No images found in {img_dir}")
            else:
                latency_data["status"] = "image_dir_not_found"
                print(f"    [SKIP] Image directory not found: {img_dir}")
        except Exception as e:
            latency_data["status"] = f"error: {e}"
            print(f"    [SKIP] Latency benchmark error: {e}")

    # ── Quality gate evaluation ─────────────────────────────────────────
    gate_results = []
    critical_failed = 0
    warning_failed = 0

    if gates_list:
        print(f"\n  === Quality Gate Evaluation ({len(gates_list)} gates) ===")
        for gate in gates_list:
            if not isinstance(gate, dict):
                continue
            result = evaluate_gate(gate, core_metrics)
            gate_results.append(result)

            icon = "✅" if result["passed"] else ("❌" if result["severity"] == "critical" else "⚠️")
            print(f"    {icon} {result['name']}: {result['reason']}")

            if not result["passed"]:
                if result["severity"] == "critical":
                    critical_failed += 1
                else:
                    warning_failed += 1

    # ── Overall result ──────────────────────────────────────────────────
    if critical_failed > 0:
        overall_result = f"FAILED — {critical_failed} critical gate(s) failed"
    elif warning_failed > 0:
        overall_result = f"PASSED WITH WARNINGS — {warning_failed} warning(s)"
    elif gates_list:
        overall_result = "PASSED — all quality gates met"
    else:
        overall_result = "EVALUATED — no quality gates configured"

    print(f"\n  {'=' * 50}")
    print(f"  Overall: {overall_result}")
    print(f"  {'=' * 50}")

    # ── Save reports ────────────────────────────────────────────────────
    eval_data = {
        "timestamp": datetime.now().isoformat(),
        "model_path": str(model_path),
        "model_metadata": model_metadata,
        "dataset_yaml": str(dataset_yaml_path),
        "split": args.split,
        "conf_threshold": args.conf,
        "iou_threshold": args.iou,
        "metrics": core_metrics,
        "per_class_metrics": per_class_metrics,
        "quality_gate_results": gate_results,
        "quality_gates_file": args.quality_gates,
        "gate_section": args.gate_section,
        "critical_gates_failed": critical_failed,
        "warning_gates_failed": warning_failed,
        "overall_result": overall_result,
        "latency_benchmark": latency_data,
        "limitations": [
            "Metrics are calculated on the provided dataset split only.",
            "Real-world performance depends on lighting, angle, scene complexity, and occlusion.",
            "A high mAP does NOT imply safety for independent navigation.",
            "Per-class metrics on small datasets may not generalize.",
        ],
    }

    # JSON report
    json_path = output_dir / "evaluation_report.json"
    json_path.write_text(json.dumps(eval_data, indent=2), encoding="utf-8")
    print(f"\n  JSON report: {json_path}")

    # Markdown report
    md_path = output_dir / "evaluation_report.md"
    generate_markdown_report(eval_data, md_path)
    print(f"  MD report:   {md_path}")

    sys.exit(1 if critical_failed > 0 else 0)


if __name__ == "__main__":
    main()
