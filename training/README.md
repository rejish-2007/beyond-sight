# Beyond Sight — Custom Object Detection Training & Android Integration

## Overview

This directory contains the complete training pipeline for a custom YOLO11n
object detector designed for the Beyond Sight assistive-vision Android app.

The local model **complements** (does not replace) the existing Gemini vision
integration. It is integrated into the Android app via `YoloTfliteDetector.kt`
behind the `useLocalYolo` feature flag.

---

## Directory Structure

```
training/
├── README.md                     ← This file
├── requirements.txt              ← Python dependencies
├── colab/
│   └── Beyond_Sight_YOLO_Training.ipynb   ← Official 19-cell Google Colab notebook
├── beyond_sight_dataset/
│   ├── dataset.yaml              ← YOLO dataset config (local paths)
│   ├── class_map.yaml            ← Canonical class ID map
│   ├── dataset_manifest.md       ← Data sources and licenses
│   ├── images/
│   │   ├── train/                ← Training images (COCO train2017 subset)
│   │   ├── val/                  ← Validation images (COCO val2017)
│   │   └── test/                 ← Disjoint held-out test images
│   ├── labels/
│   │   ├── train/                ← YOLO .txt label files
│   │   ├── val/
│   │   └── test/
│   └── reports/                  ← Auto-generated validation reports
├── scripts/
│   ├── 01_prepare_coco_subset.py ← Parallel download + convert COCO data (clean splits)
│   ├── 02_validate_dataset.py    ← Validate dataset integrity & syntax
│   ├── 03_train.py               ← Train YOLO model with checkpoint resumption
│   ├── 04_evaluate.py            ← Evaluate on held-out test set (mAP@50 review threshold 0.40)
│   ├── 05_export_tflite.py       ← Export to TFLite for Android
│   └── 06_export_parity_test.py  ← Compare PT vs TFLite predictions
└── tests/
    └── test_dataset_integrity.py ← Automated tests (32 passing)
```

---

## Quick Start (Google Colab — Recommended)

1. Open `colab/Beyond_Sight_YOLO_Training.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run cells 1 through 19 in sequential order.
4. If your Colab session is disconnected, re-run Cell 2 (Google Drive mount) and Cell 11 will automatically resume from the latest checkpoint (`last.pt`).
5. After training, download `beyond_sight_yolo.tflite` and `beyond_sight_labels.txt`.

---

## Local Run (Windows, Python 3.11)

```powershell
cd C:\Users\Rejish\AndroidStudioProjects\MyApplication\training

# 1. Install dependencies
& "C:\Users\Rejish\AppData\Local\Programs\Python\Python311\python.exe" -m pip install -r requirements.txt

# 2. Run automated test suite
& "C:\Users\Rejish\AppData\Local\Programs\Python\Python311\python.exe" -m pytest tests/ -v

# 3. Download and prepare clean COCO subset (streamed directly by URL, no 18 GB archive needed)
& "C:\Users\Rejish\AppData\Local\Programs\Python\Python311\python.exe" scripts/01_prepare_coco_subset.py `
    --output_dir beyond_sight_dataset `
    --max_train_images 2000 `
    --max_val_images 400 `
    --max_test_images 200

# 4. Validate dataset integrity
& "C:\Users\Rejish\AppData\Local\Programs\Python\Python311\python.exe" scripts/02_validate_dataset.py `
    --dataset_dir beyond_sight_dataset --nc 7

# 5. Train (requires CUDA GPU for reasonable speed; supports --resume)
& "C:\Users\Rejish\AppData\Local\Programs\Python\Python311\python.exe" scripts/03_train.py `
    --dataset_yaml beyond_sight_dataset/dataset.yaml `
    --epochs 15 --imgsz 640 --batch 8 --smoke_test `
    --project beyond_sight_runs --name bs_v1

# 6. Evaluate on held-out test set
& "C:\Users\Rejish\AppData\Local\Programs\Python\Python311\python.exe" scripts/04_evaluate.py `
    --model beyond_sight_runs/bs_v1/weights/best.pt `
    --dataset_yaml beyond_sight_dataset/dataset.yaml `
    --split test

# 7. Export to TFLite (only after evaluation passes)
& "C:\Users\Rejish\AppData\Local\Programs\Python\Python311\python.exe" scripts/05_export_tflite.py `
    --model beyond_sight_runs/bs_v1/weights/best.pt `
    --imgsz 320 --output_dir beyond_sight_export

# 8. Run export parity test
& "C:\Users\Rejish\AppData\Local\Programs\Python\Python311\python.exe" scripts/06_export_parity_test.py `
    --pt_model beyond_sight_runs/bs_v1/weights/best.pt `
    --tflite_model beyond_sight_export/beyond_sight_yolo.tflite `
    --test_images beyond_sight_dataset/images/test
```

---

## Class Map (Permanent — Canonical 7 Classes)

| Class ID | Canonical Name | Official COCO Category ID | Scope & Documentation |
|:---:|:---:|:---:|---|
| 0 | `person` | 1 | Pedestrians, seated people, children, full/partial views |
| 1 | `chair` | 62 | Armchairs, office chairs, dining chairs |
| 2 | `table` | 67 | **COCO dining table**: Specifically dining tables/desks; does not cover arbitrary low ledges or floors |
| 3 | `bottle` | 44 | Water bottles, beverage bottles (does not automatically include beverage cans) |
| 4 | `backpack` | 24 | School bags, travel rucksacks, daypacks |
| 5 | `car` | 3 | Sedans, hatchbacks, passenger vehicles, SUVs |
| 6 | `bicycle` | 2 | Road bikes, commuter bikes, mountain bicycles |

---

## Deployment & Acceptance Order

Do NOT enable `useLocalYolo = true` immediately after copying model files. The mandatory deployment order is:

1. Complete cloud training on Google Colab (T4 GPU).
2. Validate the trained checkpoint (`best.pt`).
3. Evaluate the held-out test dataset (200 images, review threshold mAP@50 ≥ 0.40).
4. Export the TFLite model (`beyond_sight_yolo.tflite`).
5. Inspect actual TFLite tensor specifications (input/output shape, dtype, NCHW/NHWC).
6. Run PyTorch-versus-TFLite parity testing on identical test images.
7. Copy validated model assets into `app/src/main/assets/`.
8. Build the Android APK (`./gradlew assembleDebug`).
9. Test on a physical Android device.
10. Measure actual inference performance (latency, memory, thermal stability).
11. Verify ML Kit fallback when model is absent or fails.
12. Enable `useLocalYolo = true` ONLY after every acceptance criterion passes.

Until then:
```kotlin
useLocalYolo = false
```
The application preserves the existing ML Kit fallback at all times.

---

## Dataset Licensing and Clean Splits

- **Training set**: Exclusively drawn from COCO `train2017` subset.
- **Validation set**: Exclusively drawn from COCO `val2017`.
- **Held-out test set**: Disjoint slice from COCO `val2017` with verified zero image overlap (`val_ids ∩ test_ids = ∅`) and SHA-256 duplicate collision verification.
- **License**: CC BY 4.0 (Creative Commons Attribution 4.0 International).
- **Attribution**: Microsoft COCO dataset (Lin et al., ECCV 2014).
- **Open Images v7**: **BLOCKED** pending per-class license verification.
- **User Images**: Private images must never be uploaded to cloud services without user authorization.

---

## Android Integration (YoloTfliteDetector)

1. Model file: `app/src/main/assets/beyond_sight_yolo.tflite`
2. Labels file: `app/src/main/assets/beyond_sight_labels.txt`
3. Dependency in `app/build.gradle.kts`:
   ```kotlin
   implementation("org.tensorflow:tensorflow-lite:2.16.1")
   ```
4. Feature flag routing in `MainViewModel.kt`:
   - `useLocalYolo: StateFlow<Boolean>` controls whether `yoloTfliteDetector` is used.
   - When enabled and model is loaded, `yoloTfliteDetector.detectObjects()` runs off the UI thread.
   - If the model is missing or fails, it automatically and silently falls back to ML Kit `LocalObjectDetector`.
   - Cloud Gemini scene analysis remains completely active and untouched.

---

## Spoken Narration Rules

- When meaningful labels exist, announces specific names: `"chair ahead."` or `"person on your left."`
- Never invents distance, route safety, or physical boundaries.
- Empty detections never assert that an area is obstacle-free.
- Continuous narration deduplicates repetitive phrases within a 2.5-second sliding window.

---

## Safety and Privacy Notice

Beyond Sight is an assistive information tool and **NOT** a certified mobility device, medical device, or safety navigation system. Monocular RGB vision cannot guarantee depth or obstacle clearance. Users must always defer to primary mobility aids (such as white canes or guide dogs) and personal judgment.
