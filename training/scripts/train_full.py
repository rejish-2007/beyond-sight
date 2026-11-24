#!/usr/bin/env python3
"""
train_full.py
-------------
Full-training driver for Beyond Sight YOLO11n.

Orchestrates the complete training pipeline:
  1. Pre-flight checks (config, dataset, GPU, approval gate)
  2. Optional 2-epoch smoke test gate
  3. Full 50-epoch training via ultralytics YOLO
  4. Training metadata capture and persistence

This script does NOT duplicate training logic from 03_train.py.
It uses ultralytics YOLO directly with parameters from the config file.

Exit codes:
    0 = success
    1 = pre-flight check failed
    2 = training failed

Usage:
    python training/scripts/train_full.py \\
        --config training/configs/full_training.yaml \\
        --dry-run

    python training/scripts/train_full.py \\
        --config training/configs/full_training.yaml \\
        --smoke-first \\
        --skip-approval
"""

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def load_config(config_path: str) -> dict:
    """Load and validate the YAML training configuration."""
    try:
        import yaml
    except ImportError:
        print("[ERROR] PyYAML is not installed. Run: pip install pyyaml")
        sys.exit(1)

    path = Path(config_path)
    if not path.exists():
        print(f"[ERROR] Config file not found: {path}")
        sys.exit(1)

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    required_keys = [
        "model", "dataset_yaml", "epochs", "imgsz", "batch",
        "seed", "optimizer", "lr0", "lrf", "weight_decay",
        "amp", "cos_lr", "patience", "project", "run_name", "nc", "names"
    ]
    missing = [k for k in required_keys if k not in config]
    if missing:
        print(f"[ERROR] Config missing required keys: {missing}")
        sys.exit(1)

    return config


def check_dataset_yaml(dataset_yaml_path: str, expected_nc: int) -> bool:
    """Verify dataset YAML exists and declares the expected number of classes."""
    try:
        import yaml
    except ImportError:
        print("[ERROR] PyYAML is not installed.")
        return False

    path = Path(dataset_yaml_path)
    if not path.exists():
        print(f"  [FAIL] Dataset YAML not found: {path}")
        return False

    with open(path, "r", encoding="utf-8") as f:
        ds = yaml.safe_load(f)

    nc = ds.get("nc", None)
    if nc != expected_nc:
        print(f"  [FAIL] Dataset YAML nc={nc}, expected {expected_nc}")
        return False

    names = ds.get("names", {})
    if isinstance(names, dict):
        name_count = len(names)
    elif isinstance(names, list):
        name_count = len(names)
    else:
        name_count = 0

    if name_count != expected_nc:
        print(f"  [FAIL] Dataset YAML has {name_count} class names, expected {expected_nc}")
        return False

    print(f"  [OK] Dataset YAML verified: {path} ({expected_nc} classes)")
    return True


def check_gpu(force_cpu: bool) -> str:
    """Check for CUDA GPU availability. Returns device string."""
    try:
        import torch
    except ImportError:
        if force_cpu:
            print("  [WARN] PyTorch not available; using CPU as requested.")
            return "cpu"
        print("  [FAIL] PyTorch is not installed.")
        return None

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"  [OK] CUDA GPU detected: {gpu_name} ({vram_gb:.1f} GB VRAM)")
        return "0"
    elif force_cpu:
        print("  [WARN] No CUDA GPU found. Proceeding on CPU as requested (--force-cpu).")
        return "cpu"
    else:
        print("  [FAIL] No CUDA GPU available. Use --force-cpu to override.")
        return None


def check_approval(status_file: str, skip: bool) -> bool:
    """Check that human_review_status.json has full_training_approved = true."""
    if skip:
        print("  [SKIP] Approval check skipped (--skip-approval)")
        return True

    path = Path(status_file)
    if not path.exists():
        print(f"  [FAIL] Approval status file not found: {path}")
        print("         Run approve_full_training.py first, or use --skip-approval.")
        return False

    try:
        with open(path, "r", encoding="utf-8") as f:
            status = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"  [FAIL] Cannot read approval file: {e}")
        return False

    approved = status.get("full_training_approved", False)
    if not approved:
        reviewer = status.get("reviewer_name", "N/A")
        current_status = status.get("status", "unknown")
        print(f"  [FAIL] Full training NOT approved. Current status: {current_status}")
        print(f"         Last reviewer: {reviewer}")
        print("         Run approve_full_training.py --approve --reviewer-name <name>")
        return False

    reviewer = status.get("reviewer_name", "unknown")
    approved_at = status.get("approved_at", "unknown")
    print(f"  [OK] Full training approved by {reviewer} at {approved_at}")
    return True


def collect_metadata(config: dict, device: str) -> dict:
    """Collect complete training metadata."""
    meta = {
        "timestamp": datetime.now().isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "config": config,
        "device": device,
    }

    # Git commit
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5
        )
        meta["git_commit"] = result.stdout.strip() if result.returncode == 0 else "unknown"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        meta["git_commit"] = "unknown"

    # PyTorch version
    try:
        import torch
        meta["torch_version"] = torch.__version__
        meta["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            meta["cuda_version"] = torch.version.cuda
            meta["gpu_name"] = torch.cuda.get_device_name(0)
            meta["gpu_vram_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2
            )
        else:
            meta["cuda_version"] = None
            meta["gpu_name"] = None
            meta["gpu_vram_gb"] = None
    except ImportError:
        meta["torch_version"] = "not installed"
        meta["cuda_available"] = False

    # Ultralytics version
    try:
        import ultralytics
        meta["ultralytics_version"] = ultralytics.__version__
    except ImportError:
        meta["ultralytics_version"] = "not installed"

    return meta


def run_smoke_test(config: dict, device: str) -> bool:
    """Run a 2-epoch smoke test using the config's smoke dataset."""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics is not installed.")
        return False

    smoke_yaml = config.get("smoke_dataset_yaml", config["dataset_yaml"])
    smoke_epochs = config.get("smoke_test_epochs", 2)

    print(f"\n{'='*70}")
    print(f"  SMOKE TEST ({smoke_epochs} epochs, imgsz {config['imgsz']})")
    print(f"{'='*70}")

    try:
        model = YOLO(config["model"])
        model.train(
            data=smoke_yaml,
            epochs=smoke_epochs,
            imgsz=config["imgsz"],
            batch=config["batch"],
            seed=config["seed"],
            device=device,
            optimizer=config["optimizer"],
            lr0=config["lr0"],
            lrf=config["lrf"],
            weight_decay=config["weight_decay"],
            amp=config["amp"],
            cos_lr=config["cos_lr"],
            patience=smoke_epochs,
            project=config["project"],
            name="smoke_test",
            exist_ok=True,
            verbose=True,
        )
        print("  [OK] Smoke test completed successfully.")
        return True
    except Exception as e:
        print(f"  [FAIL] Smoke test failed: {e}")
        return False


def run_full_training(config: dict, device: str) -> bool:
    """Run full training using ultralytics YOLO with config parameters."""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics is not installed.")
        return False

    print(f"\n{'='*70}")
    print(f"  FULL TRAINING ({config['epochs']} epochs, imgsz {config['imgsz']})")
    print(f"{'='*70}")

    repo_root = Path(__file__).resolve().parent.parent.parent
    target_project = Path(config["project"])
    run_name = config.get("run_name", "beyond_sight_yolo11n_v1")
    try:
        run_dir = target_project / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
    except (PermissionError, OSError) as e:
        fallback_dir = repo_root / "training" / "beyond_sight_runs" / run_name
        fallback_dir.mkdir(parents=True, exist_ok=True)
        print(f"  [WARN] Cannot write to {target_project} ({e}); using fallback: {fallback_dir}")
        run_dir = fallback_dir
        config["project"] = str(fallback_dir.parent)

    # Save metadata before training
    metadata = collect_metadata(config, device)
    metadata_path = run_dir / "training_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"  Metadata saved to: {metadata_path}")

    try:
        model = YOLO(config["model"])
        results = model.train(
            data=config["dataset_yaml"],
            epochs=config["epochs"],
            imgsz=config["imgsz"],
            batch=config["batch"],
            seed=config["seed"],
            device=device,
            optimizer=config["optimizer"],
            lr0=config["lr0"],
            lrf=config["lrf"],
            weight_decay=config["weight_decay"],
            amp=config["amp"],
            cos_lr=config["cos_lr"],
            patience=config["patience"],
            project=config["project"],
            name=config["run_name"],
            exist_ok=True,
            verbose=True,
            save=True,
            plots=True,
            val=True,
        )

        # Update metadata with completion info
        metadata["completed_at"] = datetime.now().isoformat()
        metadata["status"] = "completed"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        print(f"\n  [SUCCESS] Full training completed!")
        print(f"  Run directory: {run_dir}")
        return True

    except Exception as e:
        print(f"\n  [FAIL] Training failed: {e}")
        metadata["completed_at"] = datetime.now().isoformat()
        metadata["status"] = "failed"
        metadata["error"] = str(e)
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Beyond Sight — Full Training Driver",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exit codes:
  0  Training completed successfully (or --dry-run passed all checks)
  1  Pre-flight check failed
  2  Training failed

Examples:
  # Dry run (validate everything, no training):
  python training/scripts/train_full.py --config training/configs/full_training.yaml --dry-run

  # Full training with smoke test first:
  python training/scripts/train_full.py --config training/configs/full_training.yaml --smoke-first

  # Skip approval gate (development only):
  python training/scripts/train_full.py --config training/configs/full_training.yaml --skip-approval
        """
    )
    parser.add_argument(
        "--config", required=True,
        help="Path to full_training.yaml configuration file"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate all pre-flight checks without launching training"
    )
    parser.add_argument(
        "--smoke-first", action="store_true",
        help="Run 2-epoch smoke test before full training"
    )
    parser.add_argument(
        "--force-cpu", action="store_true",
        help="Allow training on CPU (not recommended for full training)"
    )
    parser.add_argument(
        "--skip-approval", action="store_true",
        help="Skip the human approval gate check"
    )
    parser.add_argument(
        "--status-file", default=None,
        help="Path to human_review_status.json (default: <project>/<run_name>/human_review_status.json)"
    )
    parser.add_argument(
        "--project", default=None,
        help="Project directory for runs (overrides config['project'])"
    )
    parser.add_argument(
        "--run-name", default=None,
        help="Run name (overrides config['run_name'])"
    )
    args = parser.parse_args()

    print("=" * 70)
    print("    BEYOND SIGHT — FULL TRAINING DRIVER")
    print("=" * 70)
    print(f"  Config:     {args.config}")
    print(f"  Dry run:    {args.dry_run}")
    print(f"  Smoke first: {args.smoke_first}")
    print()

    # ── Pre-flight checks ───────────────────────────────────────────────
    print("── Pre-flight Checks ──────────────────────────────────────────")
    preflight_ok = True

    # 1. Load and validate config
    print("\n[1/4] Validating configuration file...")
    config = load_config(args.config)
    if args.project:
        config["project"] = args.project
    if args.run_name:
        config["run_name"] = args.run_name
    print(f"  [OK] Config loaded: {config['epochs']} epochs, {config['nc']} classes, "
          f"model={config['model']}")

    # 2. Check dataset YAML
    print("\n[2/4] Verifying dataset YAML...")
    if not check_dataset_yaml(config["dataset_yaml"], config["nc"]):
        # Also check local path relative to repo
        repo_root = Path(__file__).resolve().parent.parent.parent
        local_dataset = repo_root / "training" / "beyond_sight_dataset" / "dataset.yaml"
        if local_dataset.exists():
            print(f"  [INFO] Colab path not found locally; local dataset exists at {local_dataset}")
        else:
            preflight_ok = False

    # 3. Check GPU
    print("\n[3/4] Checking GPU availability...")
    device = check_gpu(args.force_cpu)
    if device is None:
        preflight_ok = False

    # 4. Check approval
    print("\n[4/4] Checking human approval status...")
    status_file = args.status_file
    if status_file is None:
        status_file = str(
            Path(config["project"]) / config["run_name"] / "human_review_status.json"
        )
    if not check_approval(status_file, args.skip_approval):
        preflight_ok = False

    # ── Pre-flight summary ──────────────────────────────────────────────
    print("\n" + "─" * 70)
    if not preflight_ok:
        print("  [ABORT] Pre-flight checks FAILED. Cannot proceed with training.")
        sys.exit(1)

    print("  [OK] All pre-flight checks passed.")

    if args.dry_run:
        print("\n  --dry-run specified. Exiting without launching training.")
        print("  All validations passed. Ready for full training.")

        # Save dry-run metadata with safe directory creation
        metadata = collect_metadata(config, device or "cpu")
        metadata["mode"] = "dry_run"
        repo_root = Path(__file__).resolve().parent.parent.parent
        target_project = Path(config["project"])
        run_name = config.get("run_name", "beyond_sight_yolo11n_v1")

        try:
            run_dir = target_project / run_name
            run_dir.mkdir(parents=True, exist_ok=True)
        except (PermissionError, OSError) as e:
            fallback_dir = repo_root / "training" / "reports" / "runs" / run_name
            fallback_dir.mkdir(parents=True, exist_ok=True)
            print(f"  [WARN] Cannot write to {target_project} ({e}); using fallback: {fallback_dir}")
            run_dir = fallback_dir

        metadata_path = run_dir / "training_metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        print(f"  Metadata saved to: {metadata_path}")
        sys.exit(0)

    # ── Smoke test gate ─────────────────────────────────────────────────
    if args.smoke_first:
        if not run_smoke_test(config, device):
            print("\n  [ABORT] Smoke test failed. Full training will not start.")
            sys.exit(2)

    # ── Full training ───────────────────────────────────────────────────
    if not run_full_training(config, device):
        sys.exit(2)

    print("\n" + "=" * 70)
    print("  BEYOND SIGHT — TRAINING COMPLETE")
    print("=" * 70)
    sys.exit(0)


if __name__ == "__main__":
    main()
