#!/usr/bin/env python3
"""
05_export_tflite.py
--------------------
Exports a trained YOLO best.pt checkpoint to TensorFlow Lite format
for Android deployment.

Usage:
    python scripts/05_export_tflite.py \
        --model /content/beyond_sight_runs/bs_v1/weights/best.pt \
        --imgsz 320 \
        --output_dir /content/beyond_sight_export

Outputs (if successful):
    output_dir/
        beyond_sight_yolo.tflite   — exported TFLite model
        beyond_sight_labels.txt    — class labels (one per line)
        export_info.json           — tensor shapes, normalization, metadata

IMPORTANT:
  - Export is only attempted after 04_evaluate.py confirms the model meets
    acceptance thresholds.
  - This script verifies the output file exists before declaring success.
  - If export fails, the training checkpoint (best.pt) is preserved.
  - TFLite export with ultralytics does NOT automatically include NMS.
    Post-processing is required in the Android app.
  - Input tensor: float32 [1, 3, imgsz, imgsz], normalized to [0, 1].
  - Output tensor shape varies by model version (see export_info.json).
"""

import argparse
import json
import sys
import shutil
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


def verify_tflite_inference(tflite_path: Path, imgsz: int) -> dict:
    """
    Run a dummy inference to verify the exported model loads and produces output.
    Returns shape info or an error dict.
    """
    try:
        import numpy as np
        import tensorflow as tf

        interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Run dummy inference
        input_shape = input_details[0]["shape"]
        dummy_input = np.random.rand(*input_shape).astype(np.float32)
        interpreter.set_tensor(input_details[0]["index"], dummy_input)
        interpreter.invoke()

        output_shape = [
            {"index": od["index"], "shape": od["shape"].tolist(), "dtype": str(od["dtype"])}
            for od in output_details
        ]

        return {
            "status": "success",
            "input_shape": input_shape.tolist(),
            "output_tensors": output_shape,
        }
    except ImportError:
        return {
            "status": "tensorflow_not_installed",
            "note": "Install tensorflow to verify: pip install tensorflow>=2.13",
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--imgsz", type=int, default=320,
                        help="Export image size. 320 is recommended for Android to balance speed/accuracy.")
    parser.add_argument("--output_dir", default="/content/beyond_sight_export")
    parser.add_argument("--int8", action="store_true",
                        help="Export with INT8 quantization (requires calibration data — not supported in basic export)")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"[ERROR] Model not found: {model_path}")
        sys.exit(1)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics not installed.")
        sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Beyond Sight TFLite Export ===")
    print(f"  Input model : {model_path}")
    print(f"  Image size  : {args.imgsz}")
    print(f"  Output dir  : {output_dir}")

    model = YOLO(str(model_path))

    try:
        export_path = model.export(
            format="tflite",
            imgsz=args.imgsz,
            int8=args.int8,
            nms=False,  # NMS must be handled in the Android app
        )
        print(f"  Export result: {export_path}")
    except Exception as e:
        print(f"\n[ERROR] Export failed: {e}")
        print("  The training checkpoint (best.pt) is preserved.")
        print("  Common causes:")
        print("    - Missing onnx or onnx2tf packages")
        print("    - TensorFlow not installed")
        print("    - Unsupported YOLO operation")
        sys.exit(1)

    # Locate the .tflite file
    export_path = Path(export_path) if isinstance(export_path, str) else Path(str(export_path))
    tflite_candidates = list(export_path.parent.glob("*.tflite")) if export_path.is_dir() else [export_path]
    tflite_files = [f for f in tflite_candidates if f.suffix == ".tflite" and f.exists()]

    if not tflite_files:
        print("[ERROR] No .tflite file found after export. Export may have silently failed.")
        sys.exit(1)

    tflite_src = tflite_files[0]
    print(f"  TFLite file found: {tflite_src} ({tflite_src.stat().st_size / 1e6:.2f} MB)")

    # Copy to output_dir with a stable name
    tflite_dest = output_dir / "beyond_sight_yolo.tflite"
    shutil.copy2(tflite_src, tflite_dest)

    # Write labels file
    labels_dest = output_dir / "beyond_sight_labels.txt"
    labels_dest.write_text("\n".join(CLASS_LABELS) + "\n")

    # Verify inference
    print("\n  Verifying TFLite inference...")
    verify_result = verify_tflite_inference(tflite_dest, args.imgsz)
    print(f"  Verification: {verify_result['status']}")

    # Write export info
    export_info = {
        "timestamp": datetime.utcnow().isoformat(),
        "source_model": str(model_path),
        "tflite_path": str(tflite_dest),
        "labels_path": str(labels_dest),
        "image_size": args.imgsz,
        "model_size_mb": tflite_dest.stat().st_size / 1_048_576,
        "int8_quantized": args.int8,
        "nms_in_model": False,
        "input_normalization": "divide by 255.0 (pixel values 0-255 -> 0.0-1.0)",
        "input_channel_order": "RGB",
        "bbox_format": "YOLO normalized [x_center, y_center, width, height] in [0,1]",
        "confidence_threshold_recommended": 0.25,
        "nms_iou_threshold_recommended": 0.45,
        "class_labels": CLASS_LABELS,
        "verification": verify_result,
        "android_integration_notes": [
            "Load model with org.tensorflow.lite.Interpreter or Task Library (if compatible).",
            "Preprocess: resize to imgsz x imgsz, normalize to [0,1] float32, channel order RGB.",
            "Post-process: apply confidence filter, then NMS manually.",
            "Do NOT use Task Library ObjectDetectionHelper without verifying tensor compatibility.",
        ],
    }
    info_path = output_dir / "export_info.json"
    info_path.write_text(json.dumps(export_info, indent=2))

    print(f"\n  TFLite model : {tflite_dest}")
    print(f"  Labels       : {labels_dest}")
    print(f"  Export info  : {info_path}")
    print("\n=== Export complete ===")


if __name__ == "__main__":
    main()
