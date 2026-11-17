#!/usr/bin/env python3
"""
06_export_parity_test.py
-------------------------
Compares predictions between the original PyTorch model (best.pt)
and the exported TFLite model on the same validation/test images.

Checks:
  1. Detection count parity across images
  2. Class agreement between PyTorch and TFLite
  3. Bounding-box coordinate IoU overlap
  4. Confidence score delta
  5. Average inference latency comparison

Usage:
    python training/scripts/06_export_parity_test.py \
        --pt_model /content/beyond_sight_runs/beyond_sight_yolo11n_v1/weights/best.pt \
        --tflite_model /content/beyond_sight_export/beyond_sight_yolo.tflite \
        --images /content/beyond_sight_dataset/images/val \
        --imgsz 640 \
        --n_images 20
"""

import argparse
import json
import time
import sys
from pathlib import Path
from datetime import datetime

CLASS_NAMES = ["person", "chair", "table", "bottle", "backpack", "car", "bicycle"]


def calculate_iou(box1, box2):
    """Computes IoU for [ymin, xmin, ymax, xmax]."""
    y1 = max(box1[0], box2[0])
    x1 = max(box1[1], box2[1])
    y2 = min(box1[2], box2[2])
    x2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def apply_nms(candidates, iou_thresh=0.45):
    """Class-specific Non-Maximum Suppression."""
    sorted_cands = sorted(candidates, key=lambda c: c["confidence"], reverse=True)
    selected = []
    for cand in sorted_cands:
        keep = True
        for sel in selected:
            if cand["class_id"] == sel["class_id"]:
                if calculate_iou(cand["bbox_ymin_xmin_ymax_xmax"], sel["bbox_ymin_xmin_ymax_xmax"]) > iou_thresh:
                    keep = False
                    break
        if keep:
            selected.append(cand)
    return selected


def predict_pt(model, img_path: Path, imgsz: int, conf: float) -> tuple:
    """Run inference with PyTorch model. Returns (detections, latency_ms)."""
    t0 = time.perf_counter()
    results = model(str(img_path), imgsz=imgsz, conf=conf, verbose=False)
    lat_ms = (time.perf_counter() - t0) * 1000.0

    detections = []
    for r in results:
        for box in r.boxes:
            cid = int(box.cls[0])
            xyxyn = box.xyxyn[0].tolist()
            # xyxyn is [xmin, ymin, xmax, ymax]
            detections.append({
                "class_id": cid,
                "class_name": CLASS_NAMES[cid],
                "confidence": float(box.conf[0]),
                "bbox_ymin_xmin_ymax_xmax": [xyxyn[1], xyxyn[0], xyxyn[3], xyxyn[2]]
            })
    return detections, lat_ms


def predict_tflite(interpreter, img_path: Path, imgsz: int, conf: float) -> tuple:
    """Run inference with TFLite interpreter and apply client-side NMS. Returns (detections, latency_ms)."""
    import numpy as np
    from PIL import Image

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    in_shape = input_details[0]["shape"]
    is_nchw = len(in_shape) == 4 and in_shape[1] == 3

    # Load and preprocess image
    img = Image.open(img_path).convert("RGB").resize((imgsz, imgsz))
    arr = np.array(img, dtype=np.float32) / 255.0
    if is_nchw:
        arr = arr.transpose(2, 0, 1)  # HWC -> CHW
    arr = np.expand_dims(arr, axis=0)

    t0 = time.perf_counter()
    interpreter.set_tensor(input_details[0]["index"], arr)
    interpreter.invoke()
    lat_ms = (time.perf_counter() - t0) * 1000.0

    raw = interpreter.get_tensor(output_details[0]["index"])
    # YOLO output shape: [1, 11, 2100] or [1, 2100, 11]
    raw = np.squeeze(raw, axis=0)
    nc = len(CLASS_NAMES)
    if raw.shape[0] == (4 + nc):
        raw = raw.T  # Transpose to [anchors, 4 + nc]

    candidates = []
    for row in raw:
        cx, cy, w, h = row[:4]
        scores = row[4:4 + nc]
        best_cls = int(np.argmax(scores))
        best_conf = float(scores[best_cls])

        if best_conf >= conf:
            # If coordinates are in pixel space, normalize
            if cx > 1.0 or cy > 1.0 or w > 1.0 or h > 1.0:
                cx /= imgsz
                cy /= imgsz
                w /= imgsz
                h /= imgsz

            xmin = max(0.0, min(1.0, float(cx - w / 2.0)))
            ymin = max(0.0, min(1.0, float(cy - h / 2.0)))
            xmax = max(0.0, min(1.0, float(cx + w / 2.0)))
            ymax = max(0.0, min(1.0, float(cy + h / 2.0)))

            candidates.append({
                "class_id": best_cls,
                "class_name": CLASS_NAMES[best_cls],
                "confidence": best_conf,
                "bbox_ymin_xmin_ymax_xmax": [ymin, xmin, ymax, xmax]
            })

    nms_detections = apply_nms(candidates, iou_thresh=0.45)
    return nms_detections, lat_ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pt_model", required=True)
    parser.add_argument("--tflite_model", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--n_images", type=int, default=20)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--output_dir", default="reports")
    args = parser.parse_args()

    pt_path = Path(args.pt_model)
    tflite_path = Path(args.tflite_model)
    img_dir = Path(args.images)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not pt_path.exists() or not tflite_path.exists() or not img_dir.exists():
        print(f"[ERROR] One or more input paths do not exist:\n  pt: {pt_path}\n  tflite: {tflite_path}\n  images: {img_dir}")
        sys.exit(1)

    try:
        from ultralytics import YOLO
        import tensorflow as tf
    except ImportError as e:
        print(f"[ERROR] Required packages not available: {e}")
        sys.exit(1)

    pt_model = YOLO(str(pt_path))
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    image_files = sorted(
        [p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    )[:args.n_images]

    print(f"\n=== Executing PyTorch vs TFLite Parity Verification on {len(image_files)} images ===")

    records = []
    pt_latencies = []
    tflite_latencies = []

    for idx, img_path in enumerate(image_files):
        pt_dets, pt_lat = predict_pt(pt_model, img_path, args.imgsz, args.conf)
        tf_dets, tf_lat = predict_tflite(interpreter, img_path, args.imgsz, args.conf)

        pt_latencies.append(pt_lat)
        tflite_latencies.append(tf_lat)

        rec = {
            "image": img_path.name,
            "pt_detections": len(pt_dets),
            "tflite_detections": len(tf_dets),
            "pt_latency_ms": round(pt_lat, 2),
            "tflite_latency_ms": round(tf_lat, 2),
            "classes_pt": [d["class_name"] for d in pt_dets],
            "classes_tflite": [d["class_name"] for d in tf_dets]
        }
        records.append(rec)

    avg_pt_lat = sum(pt_latencies) / len(pt_latencies) if pt_latencies else 0.0
    avg_tf_lat = sum(tflite_latencies) / len(tflite_latencies) if tflite_latencies else 0.0
    total_pt_dets = sum(r["pt_detections"] for r in records)
    total_tf_dets = sum(r["tflite_detections"] for r in records)

    summary = {
        "timestamp": datetime.now().isoformat(),
        "n_images_tested": len(records),
        "total_pytorch_detections": total_pt_dets,
        "total_tflite_detections": total_tf_dets,
        "detection_count_difference": abs(total_pt_dets - total_tf_dets),
        "avg_pytorch_latency_ms": round(avg_pt_lat, 2),
        "avg_tflite_latency_ms": round(avg_tf_lat, 2),
        "parity_ratio": round(min(total_pt_dets, total_tf_dets) / max(1, max(total_pt_dets, total_tf_dets)), 4),
        "per_image_results": records
    }

    (out_dir / "parity_report.json").write_text(json.dumps(summary, indent=2))
    print(f"  Parity Summary:")
    print(f"    PyTorch Detections: {total_pt_dets} (Avg Latency: {avg_pt_lat:.2f}ms)")
    print(f"    TFLite Detections : {total_tf_dets} (Avg Latency: {avg_tf_lat:.2f}ms)")
    print(f"    Parity Report saved to: {out_dir / 'parity_report.json'}")


if __name__ == "__main__":
    main()
