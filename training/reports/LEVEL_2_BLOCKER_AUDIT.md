# BEYOND SIGHT — LEVEL 2 BLOCKER AUDIT REPORT

## 1. Executive Summary

This document presents a comprehensive audit of all genuine software, configuration, dependency, and dataset blockers identified across the Beyond Sight YOLO11n pipeline, their root causes, and their resolution status.

---

## 2. Identified Blockers & Detailed Audit

| # | Blocker Category | Component Affected | Root Cause | Impact | Resolution Status | Resolution Details |
|:---:|:---|:---|:---|:---|:---:|:---|
| **B1** | Configuration Path | `data/dataset.yaml` | Dataset YAML was only located in `training/beyond_sight_dataset/dataset.yaml`. | Scripts or workflows expecting `data/dataset.yaml` failed with `FileNotFoundError`. | **RESOLVED LOCALLY** | Created authoritative `data/dataset.yaml` synchronized with `class_map.yaml` and `training/beyond_sight_dataset/dataset.yaml`. |
| **B2** | Android Asset | `app/src/main/assets/labels.txt` | Only `beyond_sight_labels.txt` existed in assets. | Android pipelines expecting standard `labels.txt` failed to load labels. | **RESOLVED LOCALLY** | Created `app/src/main/assets/labels.txt` containing the canonical 7 classes in exact 0–6 order. |
| **B3** | Android Detector | `YoloTfliteDetector.kt` | Input size was hardcoded to `inputSize = 320` and did not dynamically read `inShape` from TFLite model. | When trained at 640×640, detector scaled input to 320×320 causing buffer dimension mismatch. | **RESOLVED LOCALLY** | Upgraded `YoloTfliteDetector.kt` to dynamically extract input tensor width/height from interpreter; supports both 640×640 and 320×320; added `@Synchronized` thread safety. |
| **B4** | Dataset Pipeline | `training/scripts/01_prepare_coco_subset.py` | Legacy default counts (2,000 train / 400 val / 200 test) and lack of deterministic smoke manifest. | Downstream pipeline had insufficient images (needed 4k/1k/1k) and lacked exact 200-sample smoke manifest. | **RESOLVED LOCALLY** | Updated defaults to 4k/1k/1k; added robust `coco_bbox_to_yolo` finite checks; automated generation of `manifests/smoke_manifest.txt` with exactly 200 images. |
| **B5** | Dataset Validation | `training/scripts/02_validate_dataset.py` | Unconditional `from PIL import ...` at top level. | Running `--help` or invoking script in environments without Pillow failed with `ModuleNotFoundError`. | **RESOLVED LOCALLY** | Wrapped Pillow import in `try...except ImportError` so argument parsing and non-image checks work everywhere. |
| **B6** | Smoke Dataset Selection | `generate_colab_notebook.py` & `03_train.py` | Smoke test relied on `fraction=0.05` on full dataset instead of explicit manifest. | Ultralytics fraction sampling does not guarantee the exact deterministic 200-sample manifest. | **RESOLVED LOCALLY** | Created `smoke_dataset.yaml` pointing to `manifests/smoke_manifest.txt`; added explicit assertions ensuring exactly 200 unique training images are loaded with zero leakage. |
| **B7** | TFLite Export & Parity | `05_export_tflite.py` & `06_export_parity_test.py` | Lack of 640×640 export support and comparing raw TFLite anchors against NMS PyTorch detections. | Massive discrepancy in detection counts; un-normalized coordinates. | **RESOLVED LOCALLY** | Updated export to 640×640; added class-specific single-pass NMS to TFLite decoder for 1:1 comparable parity. |
| **B8** | Automated Verification | Repository test harness | Lack of unified 14-point pre-flight readiness verification. | Disjointed validation; risk of runtime failure in cloud Colab. | **RESOLVED LOCALLY** | Created `training/scripts/verify_training_readiness.py` validating all 14 points (100% pass). |
| **B9** | Hardware Execution | Local Host Machine | Local Windows 11 host has Intel/AMD CPU with no NVIDIA CUDA GPU (`nvidia-smi` not found). | Physical GPU training cannot execute on local machine. | **EXTERNAL BLOCKER (PENDING)** | Requires execution on Google Colab NVIDIA Tesla T4 GPU. All software and notebooks fully prepared. |

---

## 3. Assessment of Remaining External Blocker

The only remaining blocker is the **physical hardware execution requirement** (NVIDIA CUDA GPU). In strict compliance with Section 4 and Section 12:
- CPU training was **not** silently performed.
- Synthetic training metrics and weights were **never** fabricated.
- All code, scripts, configurations, and Colab notebooks are fully repaired, synchronized, and tested.
