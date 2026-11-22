#!/usr/bin/env python3
"""
generate_approval_report.py
----------------------------
Generates a comprehensive human-review approval report for Beyond Sight.

Collects data from:
  - Training metadata (training_metadata.json)
  - Evaluation report (evaluation_report.json)
  - Quality gate results
  - Human review status (human_review_status.json)
  - Model checkpoint metadata

Outputs:
  - approval_report.md  — Markdown summary for human review
  - approval_report.json — Machine-readable approval data

This report is designed to give a human reviewer everything they need
to make an informed approve/reject decision.

Usage:
    python training/scripts/generate_approval_report.py \\
        --run-dir /content/beyond_sight_runs/beyond_sight_yolo11n_v1 \\
        --output-dir /content/beyond_sight_runs/beyond_sight_yolo11n_v1/reports

    python training/scripts/generate_approval_report.py \\
        --run-dir /content/beyond_sight_runs/beyond_sight_yolo11n_v1 \\
        --dry-run
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path


CLASS_NAMES = ["person", "chair", "table", "bottle", "backpack", "car", "bicycle"]


def sha256_file(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_json_safe(path: Path) -> dict:
    """Load JSON file, returning empty dict on error."""
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def collect_checkpoint_info(run_dir: Path) -> dict:
    """Collect information about training checkpoints."""
    weights_dir = run_dir / "weights"
    info = {
        "best_pt_exists": False,
        "last_pt_exists": False,
        "best_pt_size_mb": None,
        "last_pt_size_mb": None,
        "best_pt_sha256": None,
    }

    best_pt = weights_dir / "best.pt"
    last_pt = weights_dir / "last.pt"

    if best_pt.exists():
        info["best_pt_exists"] = True
        info["best_pt_size_mb"] = round(best_pt.stat().st_size / 1_048_576, 2)
        info["best_pt_sha256"] = sha256_file(best_pt)

    if last_pt.exists():
        info["last_pt_exists"] = True
        info["last_pt_size_mb"] = round(last_pt.stat().st_size / 1_048_576, 2)

    return info


def collect_training_plots(run_dir: Path) -> list:
    """List available training plot files."""
    plots = []
    for pattern in ["*.png", "*.jpg"]:
        for p in run_dir.glob(pattern):
            plots.append(str(p.name))
    return sorted(plots)


def generate_markdown(data: dict, output_path: Path):
    """Generate the approval report in markdown."""
    lines = [
        "# Beyond Sight — Full Training Approval Report",
        "",
        f"- **Generated**: `{data['timestamp']}`",
        f"- **Run directory**: `{data['run_dir']}`",
        f"- **Recommendation**: **{data['recommendation']}**",
        "",
    ]

    # Approval status
    status = data.get("approval_status", {})
    if status:
        icon = "✅" if status.get("full_training_approved") else "❌"
        lines.extend([
            "## Current Approval Status",
            "",
            f"- **Approved**: {icon} `{status.get('full_training_approved', False)}`",
            f"- **Status**: `{status.get('status', 'unknown')}`",
            f"- **Reviewer**: `{status.get('reviewer_name', 'N/A')}`",
            f"- **Last action**: `{status.get('approved_at', status.get('revoked_at', 'N/A'))}`",
            "",
        ])

    # Training configuration
    training_meta = data.get("training_metadata", {})
    config = training_meta.get("config", {})
    if config:
        lines.extend([
            "## Training Configuration",
            "",
            "| Parameter | Value |",
            "|:---|:---|",
            f"| Model | {config.get('model', 'N/A')} |",
            f"| Epochs | {config.get('epochs', 'N/A')} |",
            f"| Image size | {config.get('imgsz', 'N/A')} |",
            f"| Batch size | {config.get('batch', 'N/A')} |",
            f"| Optimizer | {config.get('optimizer', 'N/A')} |",
            f"| Learning rate | {config.get('lr0', 'N/A')} |",
            f"| Seed | {config.get('seed', 'N/A')} |",
            f"| Device | {training_meta.get('device', 'N/A')} |",
            f"| GPU | {training_meta.get('gpu_name', 'N/A')} |",
            f"| PyTorch | {training_meta.get('torch_version', 'N/A')} |",
            f"| Ultralytics | {training_meta.get('ultralytics_version', 'N/A')} |",
            f"| Git commit | {training_meta.get('git_commit', 'N/A')} |",
            "",
        ])

    # Checkpoint information
    ckpt = data.get("checkpoint_info", {})
    if ckpt:
        lines.extend([
            "## Checkpoints",
            "",
            "| Checkpoint | Exists | Size (MB) | SHA-256 |",
            "|:---|:---:|:---:|:---|",
            f"| best.pt | {'✅' if ckpt.get('best_pt_exists') else '❌'} | "
            f"{ckpt.get('best_pt_size_mb', 'N/A')} | "
            f"`{(ckpt.get('best_pt_sha256') or 'N/A')[:16]}...` |",
            f"| last.pt | {'✅' if ckpt.get('last_pt_exists') else '❌'} | "
            f"{ckpt.get('last_pt_size_mb', 'N/A')} | — |",
            "",
        ])

    # Evaluation results
    eval_data = data.get("evaluation", {})
    metrics = eval_data.get("metrics", {})
    if metrics:
        lines.extend([
            "## Evaluation Metrics",
            "",
            "| Metric | Value | Threshold | Status |",
            "|:---|:---:|:---:|:---:|",
        ])

        thresholds = {
            "precision_mean": ("≥ 0.35", 0.35),
            "recall_mean": ("≥ 0.30", 0.30),
            "map50": ("≥ 0.40", 0.40),
        }
        for metric_name, (thresh_str, thresh_val) in thresholds.items():
            val = metrics.get(metric_name, "N/A")
            if isinstance(val, (int, float)):
                icon = "✅" if val >= thresh_val else "❌"
                val_str = f"{val:.4f}"
            else:
                icon = "❓"
                val_str = str(val)
            lines.append(f"| {metric_name} | {val_str} | {thresh_str} | {icon} |")

        if "map50_95" in metrics:
            lines.append(
                f"| mAP@0.50:0.95 | {metrics['map50_95']:.4f} | — | — |"
            )
        if "model_size_mb" in metrics:
            sz = metrics["model_size_mb"]
            icon = "✅" if sz <= 25.0 else "⚠️"
            lines.append(f"| model_size_mb | {sz} | ≤ 25.0 | {icon} |")

        lines.append("")

    # Per-class metrics
    per_class = eval_data.get("per_class_metrics", [])
    if per_class:
        lines.extend([
            "## Per-Class AP@0.50",
            "",
            "| ID | Class | AP@0.50 |",
            "|:---:|:---|:---:|",
        ])
        for cls in per_class:
            ap = cls.get("ap50", "N/A")
            ap_str = f"{ap:.4f}" if isinstance(ap, (int, float)) else str(ap)
            lines.append(f"| {cls['class_id']} | {cls['class_name']} | {ap_str} |")
        lines.append("")

    # Quality gate summary
    gate_results = eval_data.get("quality_gate_results", [])
    if gate_results:
        passed = sum(1 for g in gate_results if g.get("passed"))
        total = len(gate_results)
        lines.extend([
            "## Quality Gate Summary",
            "",
            f"**{passed}/{total}** gates passed.",
            "",
        ])
        failed = [g for g in gate_results if not g.get("passed")]
        if failed:
            lines.append("### Failed Gates")
            lines.append("")
            for g in failed:
                lines.append(
                    f"- **{g['name']}** ({g['severity']}): {g.get('reason', 'N/A')}"
                )
            lines.append("")

    # Training plots
    plots = data.get("training_plots", [])
    if plots:
        lines.extend([
            "## Available Training Plots",
            "",
        ])
        for p in plots:
            lines.append(f"- `{p}`")
        lines.append("")

    # Reviewer action
    lines.extend([
        "## Reviewer Action Required",
        "",
        "To approve full training for deployment, run:",
        "",
        "```bash",
        "python training/scripts/approve_full_training.py \\",
        f"    --status-file {data['run_dir']}/human_review_status.json \\",
        '    --approve --reviewer-name "<your name>" \\',
        '    --reason "<approval reason>"',
        "```",
        "",
        "To revoke a previous approval:",
        "",
        "```bash",
        "python training/scripts/approve_full_training.py \\",
        f"    --status-file {data['run_dir']}/human_review_status.json \\",
        '    --revoke --reviewer-name "<your name>" \\',
        '    --reason "<revocation reason>"',
        "```",
        "",
        "> [!CAUTION]",
        "> Never approve a model based solely on automated metrics.",
        "> Always review sample predictions, per-class performance,",
        "> and training plots before approving for deployment.",
        "",
    ])

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Beyond Sight — Generate Human-Review Approval Report",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Collects training metadata, evaluation results, checkpoint info,
and approval status into a single report for human review.

Examples:
  python training/scripts/generate_approval_report.py \\
      --run-dir /content/beyond_sight_runs/beyond_sight_yolo11n_v1

  python training/scripts/generate_approval_report.py \\
      --run-dir runs/v1 --output-dir reports --dry-run
        """
    )
    parser.add_argument(
        "--run-dir", required=True,
        help="Path to the training run directory"
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Output directory for reports (default: <run-dir>/reports)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Check inputs without generating reports"
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    output_dir = Path(args.output_dir) if args.output_dir else run_dir / "reports"

    print("=" * 60)
    print("  BEYOND SIGHT — APPROVAL REPORT GENERATOR")
    print("=" * 60)
    print(f"  Run dir:    {run_dir}")
    print(f"  Output dir: {output_dir}")
    print()

    if not run_dir.exists():
        print(f"[ERROR] Run directory not found: {run_dir}")
        print("  This report should be generated after training completes.")
        sys.exit(1)

    # ── Collect data ────────────────────────────────────────────────────
    training_meta = load_json_safe(run_dir / "training_metadata.json")
    if training_meta:
        print(f"  ✓ Training metadata loaded")
    else:
        print(f"  ⚠ No training_metadata.json found (pre-training report)")

    eval_dir = run_dir / "evaluation"
    evaluation = load_json_safe(eval_dir / "evaluation_report.json")
    if not evaluation:
        # Also check reports/ subdirectory
        evaluation = load_json_safe(run_dir / "reports" / "evaluation_report.json")
    if evaluation:
        print(f"  ✓ Evaluation report loaded")
    else:
        print(f"  ⚠ No evaluation_report.json found (pre-evaluation report)")

    approval_status = load_json_safe(run_dir / "human_review_status.json")
    if approval_status:
        print(f"  ✓ Approval status loaded")
    else:
        print(f"  ⚠ No human_review_status.json found")
        approval_status = {
            "full_training_approved": False,
            "status": "not_created",
            "reviewer_name": None,
        }

    checkpoint_info = collect_checkpoint_info(run_dir)
    ckpt_count = sum([checkpoint_info["best_pt_exists"], checkpoint_info["last_pt_exists"]])
    print(f"  ✓ Checkpoints found: {ckpt_count}/2")

    training_plots = collect_training_plots(run_dir)
    if training_plots:
        print(f"  ✓ Training plots found: {len(training_plots)}")

    # Determine recommendation
    eval_result = evaluation.get("overall_result", "NOT_EVALUATED")
    critical_failed = evaluation.get("critical_gates_failed", -1)

    if critical_failed == 0:
        recommendation = "RECOMMEND APPROVAL — All critical gates passed"
    elif critical_failed > 0:
        recommendation = f"DO NOT APPROVE — {critical_failed} critical gate(s) failed"
    elif evaluation:
        recommendation = "REVIEW REQUIRED — Evaluation completed but gate status unclear"
    else:
        recommendation = "CANNOT RECOMMEND — No evaluation data available"

    print(f"\n  Recommendation: {recommendation}")

    if args.dry_run:
        print("\n  --dry-run specified. Report not saved.")
        sys.exit(0)

    # ── Build report data ───────────────────────────────────────────────
    report_data = {
        "timestamp": datetime.now().isoformat(),
        "run_dir": str(run_dir),
        "recommendation": recommendation,
        "training_metadata": training_meta,
        "evaluation": evaluation,
        "approval_status": approval_status,
        "checkpoint_info": checkpoint_info,
        "training_plots": training_plots,
    }

    # ── Save reports ────────────────────────────────────────────────────
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "approval_report.json"
    json_path.write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    print(f"\n  JSON report: {json_path}")

    md_path = output_dir / "approval_report.md"
    generate_markdown(report_data, md_path)
    print(f"  MD report:   {md_path}")

    print(f"\n  Report generation complete.")


if __name__ == "__main__":
    main()
