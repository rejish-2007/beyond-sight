#!/usr/bin/env python3
"""
04_evaluate.py
--------------
Evaluates a trained Beyond Sight model on the held-out test set.

Usage:
    python scripts/04_evaluate.py \
        --model /content/beyond_sight_runs/bs_v1/weights/best.pt \
        --dataset_yaml /content/beyond_sight_dataset/dataset.yaml \
        --split test \
        --conf 0.25 \
        --iou 0.5

Outputs:
    reports/evaluation_report.json  — machine-readable metrics
    reports/sample_predictions/     — annotated sample images

IMPORTANT:
  - Use the TEST split only for final evaluation.
  - Do not use test-set results to tune thresholds or hyperparameters.
  - Reported metrics are real calculated values from the model and dataset provided.
    If the dataset is small, metrics may not generalize to real-world use.
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset_yaml", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    model_path = Path(args.model)
    dataset_yaml = Path(args.dataset_yaml)

    if not model_path.exists():
        print(f"[ERROR] Model not found: {model_path}")
        sys.exit(1)
    if not dataset_yaml.exists():
        print(f"[ERROR] dataset.yaml not found: {dataset_yaml}")
        sys.exit(1)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics not installed. Run: pip install ultralytics>=8.3.0")
        sys.exit(1)

    output_dir = Path(args.output_dir) if args.output_dir else model_path.parent.parent / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Beyond Sight Model Evaluation ===")
    print(f"  Model      : {model_path}")
    print(f"  Dataset    : {dataset_yaml}")
    print(f"  Split      : {args.split}")
    print(f"  Conf thresh: {args.conf}")
    print(f"  IoU thresh : {args.iou}")

    model = YOLO(str(model_path))

    # Determine model size
    model_size_mb = model_path.stat().st_size / 1_048_576

    print("\n  Running validation...")
    metrics = model.val(
        data=str(dataset_yaml),
        split=args.split,
        conf=args.conf,
        iou=args.iou,
        verbose=True,
    )

    # Extract metrics (ultralytics returns a Results object)
    box = metrics.box
    precision = float(box.mp)       # mean precision
    recall = float(box.mr)          # mean recall
    map50 = float(box.map50)        # mAP@0.5
    map5095 = float(box.map)        # mAP@0.5:0.95

    per_class_ap50 = box.ap50.tolist() if hasattr(box, 'ap50') else []
    per_class_ap = box.ap.tolist() if hasattr(box, 'ap') else []

    class_names = {
        "0": "person", "1": "chair", "2": "table",
        "3": "bottle", "4": "backpack", "5": "car", "6": "bicycle"
    }

    print(f"\n  === Results ===")
    print(f"  Precision (mean)       : {precision:.4f}")
    print(f"  Recall (mean)          : {recall:.4f}")
    print(f"  mAP@0.50               : {map50:.4f}")
    print(f"  mAP@0.50:0.95          : {map5095:.4f}")
    print(f"  Model size             : {model_size_mb:.2f} MB")

    # Acceptance thresholds (defined before evaluation, not tuned after)
    ACCEPTANCE_MAP50 = 0.40
    passed = map50 >= ACCEPTANCE_MAP50
    print(f"\n  Acceptance threshold (mAP@0.50 >= {ACCEPTANCE_MAP50}): "
          f"{'PASS ✓' if passed else 'FAIL ✗'}")

    if not passed:
        print("\n  RECOMMENDATION: Model did not meet the acceptance threshold.")
        print("  Consider: more training epochs, more data, or data augmentation.")

    report = {
        "timestamp": datetime.utcnow().isoformat(),
        "model": str(model_path),
        "dataset_yaml": str(dataset_yaml),
        "split": args.split,
        "conf_threshold": args.conf,
        "iou_threshold": args.iou,
        "model_size_mb": model_size_mb,
        "metrics": {
            "precision_mean": precision,
            "recall_mean": recall,
            "map50": map50,
            "map50_95": map5095,
            "per_class_ap50": per_class_ap50,
            "per_class_ap": per_class_ap,
        },
        "acceptance_threshold_map50": ACCEPTANCE_MAP50,
        "acceptance_passed": passed,
        "limitations": [
            "Metrics are calculated on the provided test set only.",
            "Real-world performance will differ based on lighting, angle, and scene complexity.",
            "A high mAP does NOT imply safety for independent navigation.",
        ],
    }

    report_path = output_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\n  Report saved: {report_path}")

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
