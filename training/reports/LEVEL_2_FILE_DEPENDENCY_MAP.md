# BEYOND SIGHT — LEVEL 2 FILE DEPENDENCY MAP

## 1. Overview

This document maps all file dependencies, configuration bindings, script imports, and asset linkages across the Beyond Sight YOLO11n training and deployment pipeline.

```mermaid
graph TD
    subgraph Config [Canonical Configuration]
        CM[training/beyond_sight_dataset/class_map.yaml] --> DY[data/dataset.yaml]
        DY --> SY[data/smoke_dataset.yaml]
        DY --> BY[training/beyond_sight_dataset/dataset.yaml]
    end

    subgraph DatasetPipeline [Dataset Pipeline]
        S1[01_prepare_coco_subset.py] --> CM
        S1 --> MAN_TR[manifests/train_manifest.txt]
        S1 --> MAN_VA[manifests/val_manifest.txt]
        S1 --> MAN_TE[manifests/test_manifest.txt]
        S1 --> MAN_SM[manifests/smoke_manifest.txt]
        S2[02_validate_dataset.py] --> DY
    end

    subgraph TrainingPipeline [Training & Notebook Pipeline]
        GEN[training/scripts/generate_colab_notebook.py] --> NB[training/colab/beyond_sight_yolo_training.ipynb]
        S3[training/scripts/03_train.py] --> DY
        S3 --> SY
        SY --> MAN_SM
        NB --> SY
        NB --> DY
    end

    subgraph ExportParity [TFLite Export & Parity Verification]
        S4[04_evaluate.py] --> DY
        S5[05_export_tflite.py] --> TFLITE[beyond_sight_yolo.tflite]
        S5 --> EXP_INFO[export_info.json]
        S6[06_export_parity_test.py] --> TFLITE
        S6 --> DY
    end

    subgraph AndroidIntegration [Android Edge Deployment]
        ALAB[app/src/main/assets/labels.txt] --> DET[YoloTfliteDetector.kt]
        BLAB[app/src/main/assets/beyond_sight_labels.txt] --> DET
        TFLITE --> DET
        DET --> VM[MainViewModel.kt]
        VM --> CS[CameraScreen.kt]
    end

    subgraph VerificationSuite [Automated Readiness Verification]
        VR[verify_training_readiness.py] --> DY
        VR --> SY
        VR --> CM
        VR --> ALAB
        VR --> S1
        VR --> S2
        VR --> S3
        VR --> S5
        VR --> S6
        VR --> DET
        VR --> NB
        VR --> GEN
        PYTEST[test_dataset_integrity.py] --> S1
    end
```

---

## 2. Detailed Dependency Specifications

### 2.1 Canonical Class Configuration
- **Authoritative Source**: `training/beyond_sight_dataset/class_map.yaml`
- **Bound Consumers**:
  - `data/dataset.yaml`: `names` dict (0: person .. 6: bicycle)
  - `data/smoke_dataset.yaml`: `names` dict
  - `training/beyond_sight_dataset/dataset.yaml`: `names` dict
  - `app/src/main/assets/labels.txt`: lines 1..7
  - `app/src/main/assets/beyond_sight_labels.txt`: lines 1..7
  - `YoloTfliteDetector.kt`: `DEFAULT_CLASSES` companion list
  - `01_prepare_coco_subset.py`: `COCO_TO_BS` and `BS_NAMES`
  - `05_export_tflite.py`: `CLASS_LABELS` list
  - `06_export_parity_test.py`: `CLASS_NAMES` list

### 2.2 Dataset Manifests & Splits
- **`manifests/train_manifest.txt`**: 4,000 images from COCO train2017
- **`manifests/val_manifest.txt`**: 1,000 images from COCO val2017
- **`manifests/test_manifest.txt`**: 1,000 images from COCO val2017 (strictly disjoint from validation)
- **`manifests/smoke_manifest.txt`**: Exactly 200 images from `train_manifest.txt` (zero overlap with val or test)

### 2.3 Training & Export Linkages
- `03_train.py` imports `torch`, `ultralytics.YOLO`, loads `data/smoke_dataset.yaml` for smoke test and `data/dataset.yaml` for full training.
- `05_export_tflite.py` requires `best.pt`, exports `beyond_sight_yolo.tflite`, copies `labels.txt`, and generates `export_info.json`.
- `06_export_parity_test.py` loads `best.pt` via PyTorch and `beyond_sight_yolo.tflite` via `tf.lite.Interpreter`, applying single-pass NMS to generate `parity_report.json`.

### 2.4 Android Integration Linkages
- `app/src/main/assets/labels.txt` is loaded by `YoloTfliteDetector.loadLabels()` (with fallback to `beyond_sight_labels.txt` and `DEFAULT_CLASSES`).
- `beyond_sight_yolo.tflite` is loaded by `YoloTfliteDetector.loadModel()`, configuring thread-safe offline inference.
- `MainViewModel.kt` initializes `YoloTfliteDetector(applicationContext)` and gates inference behind `_useLocalYolo.value && yoloTfliteDetector.isModelAvailable`, falling back safely to ML Kit.
