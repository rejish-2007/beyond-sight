#!/usr/bin/env python3
"""
06_export_parity_test.py
-------------------------
Compares predictions between the original PyTorch model (best.pt)
and the exported TFLite model on the same test images.

Usage:
    python scripts/06_export_parity_test.py \
        --pt_model /content/beyond_sight_runs/bs_v1/weights/best.pt \
        --tflite_model /content/beyond_sight_export/beyond_sight_yolo.tflite \
        --test_images /content/beyond_sight_dataset/images/test \
        --imgsz 320 \
        --n_images 20

Reports:
    reports/parity_report.json — discrepancy summary
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime


CLASS_NAMES = ["person", "chair", "table", "bottle", "backpack", "car", "bicycle"]


def predict_pt(model, img_path: Path, imgsz: int, conf: float) -> list:
    """Run inference with PyTorch model. Returns list of dicts."""
    results = model(str(img_path), imgsz=imgsz, conf=conf, verbose=False)
    detections = []
    for r in results:
        for box in r.boxes:
            detections.append({
                "class_id": int(box.cls[0]),
                "class_name": CLASS_NAMES[int(box.cls[0])],
                "confidence": float(box.conf[0]),
                "bbox_xyxyn": box.xyxyn[0].tolist(),
            })
    return detections


def predict_tflite(interpreter, img_path: Path, imgsz: int, conf: float) -> list:
    """Run inference with TFLite interpreter. Returns list of dicts."""
    try:
        import numpy as np
        from PIL import Image

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Preprocess
        img = Image.open(img_path).convert("RGB").resize((imgsz, imgsz))
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = arr.transpose(2, 0, 1)  # HWC -> CHW
        arr = arr[np.newaxis, ...]    # Add batch dim

        interpreter.set_tensor(input_details[0]["index"], arr)
        interpreter.invoke()

        # Output shape for YOLO is [1, 4+nc, n_anchors] or [1, n_anchors, 4+nc]
        raw = interpreter.get_tensor(output_details[0]["index"])
        raw = raw.squeeze(0)

        # Try to detect output layout
        nc = len(CLASS_NAMES)
        if raw.shape[0] == (4 + nc):
            # Shape [4+nc, anchors] -> transpose to [anchors, 4+nc]
            raw = raw.T

        detections = []
        for row in raw:
            xc, yc, w, h = row[:4]
            scores = row[4:4 + nc]
            cls_id = int(np.argmax(scores))
            confidence = float(scores[cls_id])
            if confidence < conf:
                continue
            detections.append({
                "class_id": cls_id,
                "class_name": CLASS_NAMES[cls_id],
                "confidence": confidence,
                "bbox_cxcywh": [float(xc), float(yc), float(w), float(h)],
            })
        return detections
    except Exception as e:
        return [{"error": str(e)}]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pt_model", required=True)
    parser.add_argument("--tflite_model", required=True)
    parser.add_argument("--test_images", required=True)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--n_images", type=int, default=20)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--output_dir", default="reports")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
        import numpy as np
        import tensorflow as tf
    except ImportError as e:
        print(f"[ERROR] Missing dependency: {e}")
        sys.exit(1)

    pt_model_path = Path(args.pt_model)
    tflite_path = Path(args.tflite_model)
    test_dir = Path(args.test_images)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not pt_model_path.exists():
        print(f"\nRESULT: BLOCKED\nReason: PyTorch model file '{pt_model_path}' not found. Training in Google Colab must be completed first.")
        sys.exit(2)
    if not tflite_path.exists():
        print(f"\nRESULT: BLOCKED\nReason: TFLite model file '{tflite_path}' not found. Model export must be completed first.")
        sys.exit(2)
    if not test_dir.exists() or not any(test_dir.iterdir()):
        print(f"\nRESULT: BLOCKED\nReason: Test images directory '{test_dir}' is missing or empty. Run 01_prepare_coco_subset.py first.")
        sys.exit(2)

    pt_model = YOLO(str(pt_model_path))
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    image_paths = sorted(
        p for p in test_dir.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )[:args.n_images]

    print(f"\n=== Parity Test: {len(image_paths)} images ===")

    results = []
    match_count = 0
    total = 0

    for img_path in image_paths:
        pt_dets = predict_pt(pt_model, img_path, args.imgsz, args.conf)
        tfl_dets = predict_tflite(interpreter, img_path, args.imgsz, args.conf)

        pt_classes = sorted([d["class_id"] for d in pt_dets])
        tfl_classes = sorted([d["class_id"] for d in tfl_dets if "class_id" in d])

        match = pt_classes == tfl_classes
        if match:
            match_count += 1
        total += 1

        results.append({
            "image": img_path.name,
            "pt_detections": len(pt_dets),
            "tflite_detections": len(tfl_dets),
            "pt_classes": pt_classes,
            "tflite_classes": tfl_classes,
            "class_match": match,
        })
        print(f"  {img_path.name}: PT={pt_classes} TFLite={tfl_classes} {'✓' if match else '✗'}")

    match_rate = match_count / total if total > 0 else 0
    print(f"\n  Class match rate: {match_rate:.2%} ({match_count}/{total})")

    PARITY_THRESHOLD = 0.7
    passed = match_rate >= PARITY_THRESHOLD
    print(f"  Parity threshold ({PARITY_THRESHOLD:.0%}): {'PASS ✓' if passed else 'FAIL ✗'}")

    report = {
        "timestamp": datetime.utcnow().isoformat(),
        "pt_model": str(pt_model_path),
        "tflite_model": str(tflite_path),
        "images_tested": total,
        "class_match_rate": match_rate,
        "parity_threshold": PARITY_THRESHOLD,
        "passed": passed,
        "per_image_results": results,
        "notes": [
            "Class match compares sorted class ID lists only.",
            "Confidence values may differ between PT and TFLite due to quantization.",
            "A mismatch does not necessarily mean the TFLite model is wrong; review per-image results.",
        ],
    }

    report_path = output_dir / "parity_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\n  Parity report: {report_path}")

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
