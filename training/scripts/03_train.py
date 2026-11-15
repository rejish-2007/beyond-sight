#!/usr/bin/env python3
"""
03_train.py
-----------
Trains a YOLO11n (or YOLOv8n) detector on the Beyond Sight dataset.

This script:
  1. Verifies the dataset directory and dataset.yaml exist.
  2. Runs a 2-epoch smoke test to confirm everything works before the full run.
  3. Runs the full training run (default 15 epochs).
  4. Saves the training configuration alongside checkpoints.

Usage:
    python scripts/03_train.py \
        --dataset_yaml /content/beyond_sight_dataset/dataset.yaml \
        --epochs 15 \
        --imgsz 640 \
        --batch 8 \
        --project /content/beyond_sight_runs \
        --name bs_v1 \
        --smoke_test

Arguments:
    --dataset_yaml : Path to dataset.yaml
    --model        : YOLO model checkpoint (default: yolo11n.pt)
    --epochs       : Number of training epochs (default: 15)
    --imgsz        : Input image size (default: 640)
    --batch        : Batch size (default: 8, reduce if OOM)
    --seed         : Random seed (default: 42)
    --project      : Output project directory
    --name         : Run name (subdirectory under project)
    --patience     : Early stopping patience in epochs (default: 5)
    --smoke_test   : Run 2-epoch smoke test before full training
    --device       : Device override (e.g. 'cpu', '0'). Auto-detected by default.

IMPORTANT: Do not run this script until 02_validate_dataset.py exits with code 0.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime


def check_ultralytics():
    try:
        import ultralytics
        print(f"  ultralytics version: {ultralytics.__version__}")
        return True
    except ImportError:
        print("[ERROR] ultralytics is not installed.")
        print("  Run: pip install ultralytics>=8.3.0")
        return False


def run_smoke_test(model, dataset_yaml: str, project: str, device: str) -> bool:
    """Run a 2-epoch smoke test. Returns True on success."""
    from ultralytics import YOLO
    print("\n=== SMOKE TEST (2 epochs) ===")
    try:
        m = YOLO(model)
        results = m.train(
            data=dataset_yaml,
            epochs=2,
            imgsz=320,
            batch=4,
            seed=42,
            device=device,
            project=project,
            name="smoke_test",
            exist_ok=True,
            verbose=True,
            patience=2,
        )
        print("  Smoke test: PASSED")
        return True
    except Exception as e:
        print(f"  Smoke test: FAILED — {e}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_yaml", required=True)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default="/content/beyond_sight_runs")
    parser.add_argument("--name", default="bs_v1")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", action="store_true", help="Resume training from last.pt in the run directory")
    args = parser.parse_args()

    if not check_ultralytics():
        sys.exit(1)

    from ultralytics import YOLO
    import torch

    dataset_yaml = Path(args.dataset_yaml)
    if not dataset_yaml.exists():
        print(f"[ERROR] dataset.yaml not found: {dataset_yaml}")
        sys.exit(1)

    # Device detection
    device = args.device
    if device is None:
        if torch.cuda.is_available():
            device = "0"
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"  GPU detected: {gpu_name} ({vram_gb:.1f} GB VRAM)")
        else:
            device = "cpu"
            print("  No GPU detected — running on CPU. Training will be slow.")
            print("  Consider reducing batch size and epochs for CPU runs.")

    # Save config
    config = vars(args)
    config["device_resolved"] = device
    config["timestamp"] = datetime.utcnow().isoformat()

    project_dir = Path(args.project)
    project_dir.mkdir(parents=True, exist_ok=True)
    config_path = project_dir / f"{args.name}_config.json"
    config_path.write_text(json.dumps(config, indent=2))
    print(f"  Training config saved: {config_path}")

    # Optional smoke test
    if args.smoke_test:
        smoke_ok = run_smoke_test(args.model, str(dataset_yaml), args.project, device)
        if not smoke_ok:
            print("[ERROR] Smoke test failed. Fix the error above before full training.")
            sys.exit(1)

    # Full training
    print(f"\n=== FULL TRAINING ({args.epochs} epochs) ===")
    print(f"  Model   : {args.model}")
    print(f"  Data    : {dataset_yaml}")
    print(f"  Epochs  : {args.epochs}")
    print(f"  ImgSz   : {args.imgsz}")
    print(f"  Batch   : {args.batch}")
    print(f"  Device  : {device}")
    print(f"  Resume  : {args.resume}")
    print(f"  Project : {args.project}/{args.name}")

    try:
        last_ckpt = Path(args.project) / args.name / "weights" / "last.pt"
        if args.resume and last_ckpt.exists():
            print(f"  [RESUME] Found previous checkpoint: {last_ckpt}")
            model = YOLO(str(last_ckpt))
            results = model.train(resume=True)
        else:
            model = YOLO(args.model)
            results = model.train(
                data=str(dataset_yaml),
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch=args.batch,
                seed=args.seed,
                device=device,
                project=args.project,
                name=args.name,
                patience=args.patience,
                exist_ok=True,
                verbose=True,
                save=True,
                save_period=5,  # Save checkpoint every 5 epochs
            )
        best_path = Path(args.project) / args.name / "weights" / "best.pt"
        if best_path.exists():
            print(f"\n  Best checkpoint: {best_path}")
        else:
            print("\n  [WARNING] best.pt not found after training.")
        print("\n=== TRAINING COMPLETE ===")
    except MemoryError:
        print("[ERROR] Out of memory. Try reducing --batch or --imgsz.")
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] Training failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
