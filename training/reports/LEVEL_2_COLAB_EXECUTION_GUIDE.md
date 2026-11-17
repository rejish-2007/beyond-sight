# BEYOND SIGHT — LEVEL 2 GOOGLE COLAB EXECUTION GUIDE

## 1. Overview

This document provides explicit, foolproof, step-by-step instructions for running the Beyond Sight YOLO11n Level 2 smoke test on Google Colab with an NVIDIA Tesla T4 GPU.

---

## 2. Prerequisites
1. A Google account with access to [Google Colab](https://colab.research.google.com/) and Google Drive.
2. The authoritative notebook: [`training/colab/beyond_sight_yolo_training.ipynb`](file:///C:/Users/Rejish/AndroidStudioProjects/MyApplication/training/colab/beyond_sight_yolo_training.ipynb).

---

## 3. Step-by-Step Execution Protocol

### Step 1: Open Google Colab and Upload Notebook
1. Navigate to [https://colab.research.google.com/](https://colab.research.google.com/).
2. In the dialog, click the **Upload** tab.
3. Browse and select `training/colab/beyond_sight_yolo_training.ipynb` from your local project repository.

### Step 2: Configure Hardware Accelerator (T4 GPU)
1. In the Colab menu, navigate to **Runtime** $\to$ **Change runtime type**.
2. Under **Hardware accelerator**, select **T4 GPU**.
3. Verify that **GPU type** shows **T4**.
4. Click **Save**.

### Step 3: Run Stage 1 & 2 (Environment & Drive Mounting)
1. Run **Cell 1**: Displays the Beyond Sight banner and execution roadmap.
2. Run **Cell 2**: Installs exact tested dependencies (`ultralytics==8.3.0`, `pyyaml==6.0.2`, `Pillow==10.4.0`, etc.).
3. Run **Cell 3**: Verifies CUDA availability, GPU name (e.g. `Tesla T4`), VRAM ($\approx 15.8\text{ GB}$), and runs a synthetic CUDA tensor multiplication test.
4. Run **Cell 5**: Prompts you to authorize Google Drive. Click **Connect to Google Drive**.
   - Creates `/content/drive/MyDrive/BEYOND_SIGHT_YOLO/` with `weights/`, `reports/`, and `smoke_test/`.
   - Verifies persistent read/write permissions.
   - Inspects existing checkpoints to prevent overwriting.

### Step 4: Run Stages 3–5 (Dataset Preparation & Verification)
1. Run **Cell 7**: Downloads official COCO 2017 annotations archive (`annotations_trainval2017.zip`).
2. Run **Cell 8**: Streams and filters images into:
   - Training: 4,000 images (`train2017`)
   - Validation: 1,000 images (`val2017`)
   - Held-Out Test: 1,000 images (`val2017`, strictly disjoint from validation)
   - Generates `manifests/smoke_manifest.txt` with exactly 200 deterministic training images.
   - Generates `smoke_dataset.yaml` and `dataset.yaml`.
3. Run **Cell 10**: Executes bounding box quality checks and size distribution categorization.
4. Run **Cell 11**: Computes SHA-256 hashes and 64-bit dHash perceptual difference hashes to verify zero duplicates and zero split leakage.
5. Run **Cell 13**: Validates `dataset.yaml` and canonical 7-class indexing.
6. Run **Cell 14**: Renders ground truth sample images with bounding boxes.

### Step 5: Run Stage 6 (Model Architecture & 2-Epoch Smoke Test Gate)
1. Run **Cell 16**: Inspects the baseline pretrained `yolo11n.pt` architecture (2.6M parameters, anchor-free).
2. Run **Cell 17 (Automated Smoke-Test Gate)**:
   - **Loads Manifest**: Asserts exactly 200 unique training images from `smoke_manifest.txt`.
   - **Verifies Zero Leakage**: Confirms none of the 200 images exist in `images/val` or `images/test`.
   - **Trains 2 Epochs**: Runs on GPU with batch 8, image size 640×640, AdamW optimizer (`lr0=0.001`), seed 42.
   - **Validates Checkpoints**: Checks `best.pt` and `last.pt` exist, size $> 1.0\text{ MB}$, and calculates SHA-256.
   - **Tests Reload**: Reloads `last.pt` in a new model instance and asserts 7-class order.
   - **Validation Inference**: Runs inference on **exactly 20 validation images** from `images/val/`.
   - **Generates Predictions**: Saves visual prediction images to `predictions/` and detection JSON to `prediction_results.json`.
   - **Drive Mirroring**: Mirrors all 10 deliverables to Google Drive `/content/drive/MyDrive/BEYOND_SIGHT_YOLO/smoke_test/<run_id>/`.
   - **Verifies Persistence**: Checks Drive copy SHA-256 match, reloads checkpoint directly from Drive, and runs test inference.

### Step 6: Phase 6 Human Review Gate (Cell 18)
- Notebook execution automatically halts at Cell 18 before full training:
  ```python
  CONFIRM_FULL_TRAINING = False
  assert CONFIRM_FULL_TRAINING, "STOPPING AT HUMAN REVIEW GATE. Review smoke test deliverables before enabling full training."
  ```
- Open Google Drive and review:
  - `smoke_test/<run_id>/smoke_test_report.md`
  - `smoke_test/<run_id>/predictions/`
  - `smoke_test/<run_id>/prediction_results.json`
- Once satisfied, set `CONFIRM_FULL_TRAINING = True` to proceed with full 50-epoch training (Stage 7 / Cell 20+) and TFLite export (Stage 11 / Cell 30+).
