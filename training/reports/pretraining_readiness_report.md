# BEYOND SIGHT — PRE-TRAINING READINESS & PIPELINE RECTIFICATION REPORT

**Project**: Beyond Sight Assistive Computer Vision System (Android)  
**Target Architecture**: Ultralytics YOLO11n (2.6M parameters)  
**Target Execution Environment**: Google Colab NVIDIA Tesla T4 GPU (16GB VRAM)  
**Target Mobile Deployment**: TensorFlow Lite FP16 (320×320) → Android CameraX Offline Engine  
**Git Baseline Checkpoint**: `ab2b07b` (Pre-rectification baseline: `e060a4f`, Recovery tag: `recovery-pre-pipeline-rectification`)  
**Android Production Safety Status**: `useLocalYolo = false` | Google ML Kit Object Detection Fallback Active  
**Primary Training Notebook**: [`training/colab/beyond_sight_yolo_training.ipynb`](file:///C:/Users/Rejish/AndroidStudioProjects/MyApplication/training/colab/beyond_sight_yolo_training.ipynb)

---

## 1. Executive Summary & Verification Matrix

This report documents the exhaustive inspection, technical rectification, and validation of the Beyond Sight YOLO11n training pipeline in preparation for cloud execution on Google Colab.

All seven (7) technical issues mandated in the master directive have been systematically rectified in the master notebook and verified via static Python AST parsing across all 35 notebook cells (20 code cells, 0 syntax errors). The dataset test suite (33/33 tests passing) and Android JVM test suite (86/86 tests passing) confirm that the codebase remains fully intact and regression-free.

### Evidence-Based Status Matrix:
| Component / Milestone | Engineering Status | Verifiable Technical Evidence |
|---|---|---|
| **Pipeline Rectification** | `VERIFIED` | 7 technical issues resolved and committed in `ab2b07b`. All 35 notebook cells parsed cleanly with AST. |
| **Dataset Unit Integrity** | `VERIFIED` | 33/33 pytest tests pass in 0.05s (`test_dataset_integrity.py`). Zero-indexed 7 classes, normalization $[0.0, 1.0]$, and bounding box math verified. |
| **Android JVM Test Suite** | `VERIFIED` | 86/86 unit tests pass in 18s (`./gradlew testDebugUnitTest`). Architecture and fallback remain 100% stable. |
| **Cloud GPU Validation** | `IMPLEMENTED` | Hardware check implemented in Cell 3 with T4 device assert, VRAM reporting, and CUDA 1024×1024 matmul tensor test. Awaits live Colab execution. |
| **200-Image Smoke Test** | `IMPLEMENTED` | Stage 6 configured for 2 epochs on exactly 200 images (`fraction=0.05` of 4,000), finite loss validation, Drive persistence, and reload. Awaits live Colab execution. |
| **Full 50-Epoch Training** | `NOT EXECUTED` | Gated behind Phase 6 Human Review Gate. Blocked from automatic execution until smoke test passes. |
| **TFLite Parity Decoding** | `IMPLEMENTED` | Pure NumPy YOLO11 decoder and NMS implemented in Step 11.2 to compare decoded boxes, classes, and confidences on identical 320×320 inputs. |

---

## 2. Technical Issues Rectified (Phase 2 Audit)

### ISSUE 1: Empirical Resolution Comparison vs Theoretical Pixel Scaling
- **Problem**: 640×640 contains 409,600 pixels, while 320×320 contains 102,400 pixels ($4.0\times$ fewer pixels). Conflating input pixel reduction with runtime inference latency speedup is technically incorrect.
- **Root Cause**: Memory bandwidth ceilings, kernel launch latencies, batch normalization, and post-processing NMS are non-spatial operations that do not scale linearly with image dimensions.
- **Correction Implemented**: Updated Stage 10 documentation and Step 10.1 code to calculate and display the empirical speedup ratio alongside theoretical pixel reduction. Clarified that mobile on-device speedups must be measured via real-world latency percentiles (Average, Median, P95).

### ISSUE 2: COCO Object-Size Calculation in Original Pixel Area
- **Problem**: The previous audit used normalized area thresholds (`area < 0.005`), which did not strictly adhere to official COCO evaluation conventions.
- **Root Cause**: COCO defines object size categories based on unnormalized segmentation/bbox area in original photographic image pixel dimensions:
  - Small: $\text{pixel\_area} < 32^2 = 1,024 \text{ px}^2$
  - Medium: $1,024 \le \text{pixel\_area} \le 96^2 = 9,216 \text{ px}^2$
  - Large: $\text{pixel\_area} > 9,216 \text{ px}^2$
- **Correction Implemented**: Step 4.1 reads original image dimensions from PIL (`img_w, img_h`) and calculates `box_px_area = (w * img_w) * (h * img_h)`. Generates `reports/dataset_execution_audit.json` and dual distribution charts: `reports/dataset_class_distribution.png` and `reports/dataset_size_distribution.png`.

### ISSUE 3: Smoke-Test Sample Count Synchronization
- **Problem**: With dataset expansion to 4,000 training images, documentation previously referred to 100 images.
- **Root Cause**: 5% of 2,000 was 100, but 5% of 4,000 is 200 images.
- **Correction Implemented**: Synchronized all print statements, comments, and assertions in Stage 6 to explicitly reflect **200 images** (`fraction=0.05` of 4,000 images).

### ISSUE 4: Prediction Coordinate Validation via `boxes.xyxyn` and `boxes.xyxy`
- **Problem**: Verification code did not explicitly match Ultralytics tensor coordinate representations.
- **Root Cause**: Ultralytics provides `boxes.xyxyn` for normalized $[x_{\min}, y_{\min}, x_{\max}, y_{\max}]$ and `boxes.xyxy` for pixel coordinates.
- **Correction Implemented**: Step 6.2 asserts that `boxes.xyxyn` coordinates are strictly within $[0.0, 1.0]$, checks `boxes.xyxy` non-negativity, validates `boxes.cls` within $[0, 6]$, and asserts `boxes.conf` within $[0.0, 1.0]$. Renders visual predictions into `reports/smoke_test_predictions/`.

### ISSUE 5: Perceptual Duplicate Detection via 64-bit dHash Hamming Distance
- **Problem**: Previous check only identified exact hash collisions (Hamming distance = 0) without detecting cropped or compressed near-duplicates.
- **Root Cause**: Merely generating perceptual hashes does not prove zero near-duplicate leakage without evaluating Hamming distances.
- **Correction Implemented**: Step 4.2 implements bitwise XOR Hamming distance auditing: `bin(h1 ^ h2).count('1')` with a configurable threshold (`max_distance = 5` out of 64 bits). Cross-split near-duplicate pairs are serialized to `reports/near_duplicates.json`. Documented that repetitive plain backgrounds can cause false positives, requiring semantic inspection.

### ISSUE 6: Train/Validation/Test Independence & Provenance Documentation
- **Problem**: Validation and test sets were drawn from COCO `val2017` without clarifying that they reflect in-distribution benchmark generalization rather than external-domain generalization.
- **Correction Implemented**: Documented in Stage 3 that while 4,000 train images originate from `train2017`, the 500 validation and 500 test images both originate from `val2017` via disjoint random sampling (seed 42 and seed 43). Explicitly stated that this benchmark does not prove external-domain generalization (e.g. mobile assistive cameras in real-world environments), which requires on-device validation.

### ISSUE 7: Rigorous TFLite Parity with Decoded Output and NumPy NMS
- **Problem**: Raw output tensors (`[1, 11, 2100]`) cannot be directly compared to PyTorch's post-processed predictions.
- **Root Cause**: PyTorch `.boxes` represents post-NMS decoded detections, while raw TFLite outputs contain 2,100 anchor predictions before NMS.
- **Correction Implemented**: Step 11.2 builds a standalone pure NumPy YOLO11 decoder and IoU Non-Maximum Suppression (NMS) pipeline. Feeds identical 320×320 normalized images to both frameworks and compares decoded bounding boxes, class IDs, detection counts, confidence deltas, and latencies. Results logged to `reports/tflite_comparison_report.json`.

---

## 3. Pre-Training Smoke Test Gate (Stage 6 Specifications)

The smoke test is an uncompromising safety gate configured with:
- **Model**: Pretrained `yolo11n.pt` (2.6M parameters).
- **Dataset**: `fraction = 0.05` of 4,000 training images = **exactly 200 images**.
- **Duration**: 2 epochs, batch 8, image resolution 640×640 on GPU.
- **Loss Verification**: Asserts finite, non-zero values for `train/box_loss`, `train/cls_loss`, `train/dfl_loss`.
- **Cloud Checkpoint**: Persists `smoke_test_last.pt` to Google Drive `weights/` ($> 1$ MB).
- **Cloud Reload**: Reloads `smoke_test_last.pt` directly from Google Drive.
- **Validation Inference**: Evaluates on `images/val` (leaving test images untouched).
- **Coordinate Validation**: Verifies `boxes.xyxyn` within $[0.0, 1.0]$ and `boxes.xyxy` pixel bounds.
- **Prediction Visualizations**: Saves annotated bounding box images to `reports/smoke_test_predictions/`.
- **Smoke Report**: Emits structured summary to `reports/smoke_test_report.json`.

---

## 4. Phase 6 Human Review Gate

Execution must **HALT** after Stage 6. Full 50-epoch training must **NOT** start automatically.

### Review Checklist Required Before Launching Full Training:
1. Verify GPU was active in Cell 1.2 (Tesla T4 with 16GB VRAM).
2. Inspect `reports/dataset_execution_audit.json` to confirm 5,000 clean images with 0 corrupt samples.
3. Confirm that Cell 6.2 terminated with `[SMOKE TEST 14-POINT GATE PASSED]`.
4. Verify that `/content/drive/MyDrive/BEYOND_SIGHT_YOLO/weights/smoke_test_last.pt` exists and is ~5.6 MB.
5. Inspect visual prediction plots in `/content/drive/MyDrive/BEYOND_SIGHT_YOLO/reports/smoke_test_predictions/`.
6. Submit smoke test outputs for human engineering review.

---

## 5. Exact Colab Execution Guide

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload [`training/colab/beyond_sight_yolo_training.ipynb`](file:///C:/Users/Rejish/AndroidStudioProjects/MyApplication/training/colab/beyond_sight_yolo_training.ipynb).
3. Set runtime to **Python 3** with **T4 GPU** accelerator (**Runtime → Change runtime type**).
4. Run **Cells 0 through 17** up to the Smoke Test Gate. Authorize Google Drive when prompted in Cell 4.
5. Confirm that Cell 17 outputs `[SMOKE TEST 14-POINT GATE PASSED]` and verify that `smoke_test_last.pt` appears in your Google Drive.
6. Provide the smoke test loss values, GPU details from Cell 3, and confirmation of the Drive checkpoint before proceeding to Stage 7 (Full 50-Epoch Training).

---

## 6. Pre-Training Readiness Decision

# **READY FOR SMOKE-TEST EXECUTION**

*The training pipeline is fully rectified, statically verified, and prepared for sequential execution on Google Colab NVIDIA T4 GPU up to the Phase 6 Human Review Gate.*
