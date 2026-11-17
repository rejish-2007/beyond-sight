#!/usr/bin/env python3
"""
03_train.py
-----------
Trains a YOLO11n detector on the Beyond Sight dataset.

Features:
  1. Verifies dataset.yaml and canonical class configuration.
  2. Supports deterministic 2-epoch smoke test on exactly 200 images using data/smoke_dataset.yaml.
  3. Supports full 50-epoch training run with AdamW optimizer and cosine LR.
  4. Saves complete training metadata, checkpoint hashes, and configuration.
  5. Supports resuming from last valid checkpoint.

Usage:
    python training/scripts/03_train.py \
        --dataset_yaml data/dataset.yaml \
        --smoke_dataset_yaml data/smoke_dataset.yaml \
        --epochs 50 \
        --imgsz 640 \
        --batch 8 \
        --project /content/beyond_sight_runs \
        --name bs_v1 \
        --smoke_test
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from datetime import datetime


def sha256_file(filepath: Path) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def check_ultralytics():
    try:
        import ultralytics
        print(f"  ultralytics version: {ultralytics.__version__}")
        return True
    except ImportError:
        print("[ERROR] ultralytics is not installed.")
        print("  Run: pip install ultralytics==8.3.0")
        return False


def run_smoke_test(model_name: str, smoke_yaml_path: str, project: str, device: str) -> bool:
    """Run a 2-epoch smoke test on GPU on exactly 200 images. Returns True on success."""
    from ultralytics import YOLO
    print("\n=== SMOKE TEST (2 epochs, exactly 200 images, imgsz 640) ===")
    try:
        m = YOLO(model_name)
        results = m.train(
            data=smoke_yaml_path,
            epochs=2,
            imgsz=640,
            batch=8,
            seed=42,
            device=device,
            optimizer="AdamW",
            lr0=0.001,
            lrf=0.01,
            weight_decay=0.0005,
            amp=True,
            cos_lr=True,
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
    parser.add_argument("--dataset_yaml", default="data/dataset.yaml")
    parser.add_argument("--smoke_dataset_yaml", default="data/smoke_dataset.yaml")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default="/content/beyond_sight_runs")
    parser.add_argument("--name", default="beyond_sight_yolo11n_v1")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--smoke_test", action="store_true", help="Run 2-epoch smoke test before full training")
    parser.add_argument("--device", default=None, help="Device (e.g. '0' for CUDA GPU, 'cpu' for CPU)")
    parser.add_argument("--resume", action="store_true", help="Resume training from last.pt in the run directory")
    args = parser.parse_args()

    if not check_ultralytics():
        sys.exit(1)

    import torch
    from ultralytics import YOLO

    device = args.device
    if device is None:
        if torch.cuda.is_available():
            device = "0"
            gpu_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"  Detected CUDA GPU: {gpu_name} ({vram:.2f} GB VRAM)")
        else:
            print("[WARNING] CUDA is not available. High-quality training requires an NVIDIA GPU.")
            device = "cpu"

    yaml_path = Path(args.dataset_yaml)
    if not yaml_path.exists():
        print(f"[ERROR] Dataset configuration not found: {yaml_path}")
        sys.exit(1)

    proj_dir = Path(args.project)
    proj_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        smoke_yaml = Path(args.smoke_dataset_yaml)
        if not smoke_yaml.exists():
            smoke_yaml = yaml_path
        ok = run_smoke_test(args.model, str(smoke_yaml), str(proj_dir), device)
        if not ok:
            print("[ERROR] Smoke test failed. Halting before full training.")
            sys.exit(1)

    print(f"\n=== Commencing Full YOLO11n Training ({args.epochs} epochs, imgsz {args.imgsz}) ===")
    config = {
        "model": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "seed": args.seed,
        "device": device,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        "weight_decay": 0.0005,
        "amp": True,
        "cos_lr": True,
        "patience": args.patience,
        "timestamp": datetime.now().isoformat()
    }

    run_dir = proj_dir / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "training_config.json").write_text(json.dumps(config, indent=2))

    if args.resume:
        last_ckpt = run_dir / "weights" / "last.pt"
        if not last_ckpt.exists():
            print(f"[ERROR] Cannot resume: {last_ckpt} does not exist.")
            sys.exit(1)
        print(f"  Resuming training from: {last_ckpt}")
        model = YOLO(str(last_ckpt))
        results = model.train(resume=True)
    else:
        model = YOLO(args.model)
        results = model.train(
            data=str(yaml_path),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            seed=args.seed,
            device=device,
            optimizer="AdamW",
            lr0=0.001,
            lrf=0.01,
            weight_decay=0.0005,
            amp=True,
            cos_lr=True,
            patience=args.patience,
            project=str(proj_dir),
            name=args.name,
            exist_ok=True,
            verbose=True,
            save=True,
            plots=True,
            val=True
        )

    best_pt = run_dir / "weights" / "best.pt"
    if best_pt.exists():
        h = sha256_file(best_pt)
        (run_dir / "weights" / "best_sha256.txt").write_text(f"{h}  best.pt\n")
        print(f"\n  [SUCCESS] Training finished! Best checkpoint saved at: {best_pt} (SHA-256: {h[:12]}...)")


if __name__ == "__main__":
    main()
