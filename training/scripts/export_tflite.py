#!/usr/bin/env python3
"""
export_tflite.py
----------------
Full TFLite export driver for Beyond Sight YOLO11n.

Provides standard entrypoint for exporting PyTorch best.pt to TFLite
and running post-export verification.

Reuses 05_export_tflite.py under the hood, ensuring compatibility and
zero redundant duplication.

Usage:
    python training/scripts/export_tflite.py \\
        --model /content/beyond_sight_runs/beyond_sight_yolo11n_v1/weights/best.pt \\
        --output-dir /content/beyond_sight_export \\
        --verify

    python training/scripts/export_tflite.py --dry-run
"""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Beyond Sight — Export PyTorch YOLO11n to TFLite with Verification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", default=None, help="Path to best.pt checkpoint")
    parser.add_argument("--imgsz", type=int, default=640, help="Input resolution (default: 640)")
    parser.add_argument("--output-dir", default=None, help="Export output directory")
    parser.add_argument("--int8", action="store_true", help="INT8 quantization flag")
    parser.add_argument("--verify", action="store_true", help="Run verify_tflite.py after export")
    parser.add_argument("--dry-run", action="store_true", help="Validate export pipeline without executing model export")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    script_05 = repo_root / "training" / "scripts" / "05_export_tflite.py"
    script_verify = repo_root / "training" / "scripts" / "verify_tflite.py"

    print("=" * 70)
    print("     BEYOND SIGHT — TFLITE EXPORT & VERIFICATION DRIVER")
    print("=" * 70)
    print(f"  Dry run: {args.dry_run}")
    print(f"  Verify:  {args.verify}")

    if args.dry_run:
        print("  ✓ Verifying required export scripts:")
        if not script_05.exists():
            print(f"    ✗ Missing export script: {script_05}")
            sys.exit(1)
        print(f"    ✓ Found export script: {script_05.name}")

        if not script_verify.exists():
            print(f"    ✗ Missing verification script: {script_verify}")
            sys.exit(1)
        print(f"    ✓ Found verification script: {script_verify.name}")

        labels_path = repo_root / "app" / "src" / "main" / "assets" / "labels.txt"
        if not labels_path.exists():
            print(f"    ✗ Missing canonical labels: {labels_path}")
            sys.exit(1)
        print(f"    ✓ Canonical Android labels verified: {labels_path.name}")

        print("  All export pre-flight checks passed (dry-run).")
        sys.exit(0)

    if not args.model:
        print("[ERROR] --model is required when not running in --dry-run mode.")
        sys.exit(1)

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"[ERROR] Model file not found: {model_path}")
        sys.exit(1)

    out_dir = args.output_dir or str(model_path.parent.parent / "export")

    # Delegate to 05_export_tflite.py
    cmd = [
        sys.executable,
        str(script_05),
        "--model", str(model_path),
        "--imgsz", str(args.imgsz),
        "--output_dir", str(out_dir),
    ]
    if args.int8:
        cmd.append("--int8")

    print(f"\n  Running export via 05_export_tflite.py...")
    res = subprocess.run(cmd)
    if res.returncode != 0:
        print(f"[ERROR] TFLite export failed with code {res.returncode}")
        sys.exit(res.returncode)

    if args.verify:
        tflite_model = Path(out_dir) / "beyond_sight_yolo.tflite"
        labels_file = Path(out_dir) / "labels.txt"
        gates_file = repo_root / "training" / "configs" / "quality_gates.yaml"

        print(f"\n  Running post-export verification...")
        verify_cmd = [
            sys.executable,
            str(script_verify),
            "--model", str(tflite_model),
            "--labels", str(labels_file),
            "--quality-gates", str(gates_file),
        ]
        v_res = subprocess.run(verify_cmd)
        sys.exit(v_res.returncode)

    sys.exit(0)


if __name__ == "__main__":
    main()
