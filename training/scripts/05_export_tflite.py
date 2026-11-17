#!/usr/bin/env python3
"""
05_export_tflite.py
--------------------
Exports a trained YOLO11n PyTorch checkpoint (best.pt) to TensorFlow Lite format
for offline, privacy-preserving Android edge deployment in Beyond Sight.

Outputs:
    output_dir/
        beyond_sight_yolo.tflite   — exported TFLite model
        labels.txt                 — canonical 7 class labels (one per line)
        beyond_sight_labels.txt    — backup canonical labels
        export_info.json           — input/output tensor shapes, normalization, metadata

Usage:
    python training/scripts/05_export_tflite.py \
        --model /content/beyond_sight_runs/beyond_sight_yolo11n_v1/weights/best.pt \
        --imgsz 640 \
        --output_dir /content/beyond_sight_export
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from datetime import datetime

CLASS_LABELS = [
    "person",
    "chair",
    "table",
    "bottle",
    "backpack",
    "car",
    "bicycle",
]


def sha256_file(filepath: Path) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_tflite_inference(tflite_path: Path, imgsz: int) -> dict:
    """
    Runs dummy inference to verify that the exported model loads and executes.
    Returns input/output tensor details.
    """
    try:
        import numpy as np
        import tensorflow as tf

        interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        in_shape = input_details[0]["shape"]
        dummy_input = np.random.rand(*in_shape).astype(np.float32)
        interpreter.set_tensor(input_details[0]["index"], dummy_input)
        interpreter.invoke()

        out_tensors = [
            {
                "index": od["index"],
                "name": od.get("name", "output"),
                "shape": od["shape"].tolist(),
                "dtype": str(od["dtype"]),
            }
            for od in output_details
        ]

        return {
            "status": "success",
            "input_shape": in_shape.tolist(),
            "input_dtype": str(input_details[0]["dtype"]),
            "output_tensors": out_tensors,
        }
    except ImportError:
        return {
            "status": "tensorflow_not_installed",
            "note": "Install tensorflow to verify locally: pip install tensorflow",
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to best.pt or checkpoint")
    parser.add_argument("--imgsz", type=int, default=640, help="Input resolution (default: 640)")
    parser.add_argument("--output_dir", default="/content/beyond_sight_export")
    parser.add_argument("--int8", action="store_true", help="INT8 quantization flag")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"[ERROR] Model file not found: {model_path}")
        sys.exit(1)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Exporting {model_path.name} to TensorFlow Lite ({args.imgsz}x{args.imgsz}) ===")

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics is required for TFLite export.")
        sys.exit(1)

    model = YOLO(str(model_path))

    # Export to TFLite format
    # format='tflite', imgsz=args.imgsz, int8=args.int8
    exported_path_str = model.export(
        format="tflite",
        imgsz=args.imgsz,
        int8=args.int8,
        verbose=True
    )
    exported_path = Path(exported_path_str)

    target_tflite = out_dir / "beyond_sight_yolo.tflite"
    if exported_path.is_file():
        shutil.copy2(exported_path, target_tflite)
    elif exported_path.is_dir():
        # In some versions, export produces a directory containing the .tflite file
        candidates = list(exported_path.glob("*.tflite"))
        if candidates:
            shutil.copy2(candidates[0], target_tflite)
        else:
            print(f"[ERROR] Could not find .tflite in exported directory: {exported_path}")
            sys.exit(1)

    print(f"  Exported TFLite model: {target_tflite} ({target_tflite.stat().st_size / 1e6:.2f} MB)")
    tflite_hash = sha256_file(target_tflite)

    # Write labels.txt and beyond_sight_labels.txt
    labels_content = "\n".join(CLASS_LABELS) + "\n"
    (out_dir / "labels.txt").write_text(labels_content)
    (out_dir / "beyond_sight_labels.txt").write_text(labels_content)

    # Verification of inference
    verification = verify_tflite_inference(target_tflite, args.imgsz)

    export_metadata = {
        "model_source": str(model_path.resolve()),
        "export_timestamp": datetime.now().isoformat(),
        "imgsz": args.imgsz,
        "classes": CLASS_LABELS,
        "num_classes": len(CLASS_LABELS),
        "tflite_sha256": tflite_hash,
        "tflite_size_bytes": target_tflite.stat().st_size,
        "quantization": "INT8" if args.int8 else "FP32/FP16",
        "verification": verification,
        "normalization": {
            "scale": "1/255.0",
            "range": "[0.0, 1.0]",
            "channel_order": "RGB"
        },
        "post_processing": {
            "nms_embedded": False,
            "nms_required_in_client": True,
            "default_conf_threshold": 0.25,
            "default_iou_threshold": 0.45
        }
    }

    (out_dir / "export_info.json").write_text(json.dumps(export_metadata, indent=2))
    print(f"  Saved metadata to: {out_dir / 'export_info.json'}")
    print(f"\n[SUCCESS] TFLite export completed successfully!")


if __name__ == "__main__":
    main()
