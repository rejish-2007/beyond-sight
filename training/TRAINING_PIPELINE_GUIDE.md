# Beyond Sight — YOLO11n Complete Training & Deployment Guide

> **Architecture**: Ultralytics YOLO11n  
> **Target Device**: Android Edge Deployment (TFLite Float16/Int8) with Gemini Vision Fallback  
> **Canonical Classes (7)**: `person(0)`, `chair(1)`, `table(2)`, `bottle(3)`, `backpack(4)`, `car(5)`, `bicycle(6)`  
> **Training Target Hardware**: Google Colab NVIDIA Tesla T4 GPU

---

## 1. Pipeline Architecture & Phases

```
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│     PHASE B     │       │     PHASE C     │       │     SMOKE       │
│ Dataset & YAML  │ ────> │ Pre-Flight &    │ ────> │ 2-Epoch Colab   │
│ Validation      │       │ Config Checks   │       │ Smoke Gate      │
└─────────────────┘       └─────────────────┘       └────────┬────────┘
                                                             │
                                                             ▼
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│     PHASE E     │       │     PHASE D     │       │     PHASE F     │
│ TFLite Export & │ <──── │ Model Evaluation│ <──── │ Human Review &  │
│ Verification    │       │ & Quality Gates │       │ Explicit Approv.│
└────────┬────────┘       └─────────────────┘       └─────────────────┘
         │
         ▼
┌─────────────────┐       ┌─────────────────┐
│     PHASE G     │       │     ANDROID     │
│ GitHub Actions  │ ────> │ Offline TFLite  │
│ Automation (CI) │       │ Edge Deployment │
└─────────────────┘       └─────────────────┘
```

---

## 2. Directory & Configuration Layout

```
training/
├── configs/
│   ├── full_training.yaml         # Canonical 50-epoch training hyperparams
│   └── quality_gates.yaml         # Acceptance thresholds (mAP@50 >= 0.40, precision, size)
├── colab/
│   └── beyond_sight_yolo_training.ipynb  # Primary Colab execution notebook
├── scripts/
│   ├── 01_prepare_coco_subset.py  # COCO 2017 downloader & YOLO format converter
│   ├── 02_validate_dataset.py     # Deep dataset integrity & bbox validator
│   ├── 03_train.py                # Single-script smoke/full trainer
│   ├── 04_evaluate.py             # Evaluation script on held-out test split
│   ├── 05_export_tflite.py        # TFLite exporter with labels generation
│   ├── 06_export_parity_test.py   # PyTorch vs TFLite parity comparator
│   ├── validate_manifests.py      # Cross-location YAML and manifest checker
│   ├── audit_class_distribution.py# Per-class instance & imbalance auditor
│   ├── train_full.py              # Full training driver with pre-flight gates
│   ├── evaluate_model.py          # Enhanced evaluator with quality gate checks
│   ├── export_tflite.py           # Standardized export & verification driver
│   ├── verify_tflite.py           # Tensor metadata & FlatBuffer inspector
│   ├── approve_full_training.py   # Human review state machine manager
│   ├── generate_approval_report.py# Markdown/JSON approval summary generator
│   ├── generate_colab_notebook.py # Notebook generator from source
│   └── verify_training_readiness.py # 14-point readiness verification suite
└── reports/
    ├── training_readiness_report.md
    ├── manifest_validation_report.json
    ├── class_distribution_report.md
    └── tflite_verification_report.md
```

---

## 3. Step-by-Step Google Colab Execution

### Step 1: Open Notebook & Connect GPU
1. Upload or open `training/colab/beyond_sight_yolo_training.ipynb` in [Google Colab](https://colab.research.google.com).
2. Go to **Runtime → Change runtime type** and select **T4 GPU**.
3. Verify GPU access via Cell 1 (`!nvidia-smi`).

### Step 2: Mount Google Drive & Environment Setup
- Run Cells 2–4 to mount Google Drive for persistent checkpoints, install pinned dependencies (`ultralytics==8.3.0`), and verify directory paths.

### Step 3: Dataset Preparation & Validation
- Run Cells 5–7 to prepare the 4,000-train / 1,000-val / 1,000-test COCO subset and the 200-image deterministic smoke subset.
- Cell 7 runs `02_validate_dataset.py` and `validate_manifests.py` to confirm zero cross-split leakage.

### Step 4: Level 2 Smoke Test Gate (2 Epochs, 200 Images)
- Cell 8 runs the 2-epoch smoke test on exactly 200 images with `batch=8, imgsz=640, optimizer=AdamW, seed=42`.
- Cells 9–11 reload the generated checkpoint, perform validation inference on 20 held-out images, and verify checkpoint integrity (`best.pt` > 1 MB, SHA-256 computed).

### Step 5: Human Review Gate (Cell 12)
- Cell 12 displays a non-blocking diagnostic dashboard containing:
  - Smoke training loss curves
  - Validation metrics & class distribution
  - Visualized predictions on sample images
  - Initial state: `human_review_status.json` set to `HUMAN_REVIEW_PENDING` (`full_training_approved: false`).
- Does **not** block notebook progression with assertions.

### Step 6: Reviewer Approval & Full Training Commencement
To approve full 50-epoch training, run:
```bash
python training/scripts/approve_full_training.py \
    --status-file /content/beyond_sight_runs/human_review_status.json \
    --approve \
    --reviewer-name "<Your Name>" \
    --reason "Smoke test loss decreased, zero NaN, checkpoint verified"
```
Then proceed with full training:
```bash
python training/scripts/train_full.py \
    --config training/configs/full_training.yaml
```

### Step 7: Model Evaluation Against Quality Gates
```bash
python training/scripts/evaluate_model.py \
    --model /content/beyond_sight_runs/beyond_sight_yolo11n_v1/weights/best.pt \
    --dataset-yaml /content/beyond_sight_dataset/dataset.yaml \
    --quality-gates training/configs/quality_gates.yaml \
    --split test
```

### Step 8: TFLite Export & Android Edge Verification
```bash
python training/scripts/export_tflite.py \
    --model /content/beyond_sight_runs/beyond_sight_yolo11n_v1/weights/best.pt \
    --output-dir /content/beyond_sight_export \
    --verify
```

---

## 4. Quality Gate Acceptance Standards

| Gate | Target Metric | Required Threshold | Severity |
|:---|:---|:---:|:---:|
| **mAP@0.50 Minimum** | `map50` | `≥ 0.40` | Critical |
| **Mean Precision** | `precision_mean` | `≥ 0.35` | Critical |
| **Mean Recall** | `recall_mean` | `≥ 0.30` | Critical |
| **Model Size Limit** | `model_size_mb` | `≤ 25.0 MB` | Warning |
| **All Classes Detected** | `classes_with_detections` | `≥ 7` | Warning |
| **TFLite Interpreter Load** | `tflite_load_success` | `== True` | Critical |
| **TFLite Output Channels** | `output_num_classes` | `≥ 7` | Critical |
| **PyTorch-TFLite Parity** | `parity_ratio` | `≥ 0.70` | Warning |

---

## 5. Android Integration & Safety Rules

1. **Feature Flag**:
   - `app/src/main/java/.../MainViewModel.kt` maintains `useLocalYolo = false` by default.
   - Only toggle to `true` after real device testing and evaluation approval.
2. **Offline Fallback**:
   - `YoloTfliteDetector.kt` automatically falls back to ML Kit `LocalObjectDetector` if the `.tflite` model is missing or fails.
3. **Spoken Output Constraints**:
   - Announcements state class names (e.g. `"chair ahead"`, `"person on your left"`).
   - Never fabricate depth, distance, or safe path assertions.
