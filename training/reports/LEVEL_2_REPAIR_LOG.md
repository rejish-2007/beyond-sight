# BEYOND SIGHT — LEVEL 2 REPAIR LOG

## 1. Overview
This log documents every file created, modified, or repaired during the Level 2 audit and blocker removal process.

---

## 2. Itemized Repair Log

### 1. `data/dataset.yaml`
- **Action**: Created
- **Reason**: Provided authoritative single source of truth for YOLO training at standard root path `data/dataset.yaml`.
- **Changes**: Configured path `/content/beyond_sight_dataset`, splits `images/train`, `images/val`, `images/test`, `nc: 7`, canonical names 0..6.
- **Verification**: Verified via PyYAML and check 4 of `verify_training_readiness.py`.

### 2. `data/smoke_dataset.yaml` & `training/beyond_sight_dataset/smoke_dataset.yaml`
- **Action**: Created
- **Reason**: Addressed Section 5 issue: Ultralytics `fraction=0.05` does not guarantee deterministic selection from the smoke manifest.
- **Changes**: Configured `train: manifests/smoke_manifest.txt` pointing directly to the exact 200 training images, while keeping validation on `images/val`.
- **Verification**: Verified in `03_train.py` and notebook Step 6.2.

### 3. `app/src/main/assets/labels.txt`
- **Action**: Created
- **Reason**: Missing standard label file in Android assets.
- **Changes**: Added canonical 7 labels in exact order: `person`, `chair`, `table`, `bottle`, `backpack`, `car`, `bicycle`.
- **Verification**: Unit tested in `YoloTfliteDetectorTest.kt` (`testLabelsTxtFileInAssetsMatchesCanonicalOrder`).

### 4. `app/src/main/java/com/example/myapplication/vision/YoloTfliteDetector.kt`
- **Action**: Modified & Repaired
- **Reason**: Hardcoded `inputSize = 320` caused buffer size mismatch when models are exported at 640×640; lacked multi-candidate label file resolution.
- **Changes**: Dynamically inspects `interp.getInputTensor(0).shape()` to determine `modelInputWidth` and `modelInputHeight`; added fallback resolution for labels (`labelsFileName`, `labels.txt`, `beyond_sight_labels.txt`); maintained `@Synchronized` thread-safety on `detectObjects()` and `close()`.
- **Verification**: 87/87 Android JVM unit tests passed.

### 5. `app/src/test/java/com/example/myapplication/vision/YoloTfliteDetectorTest.kt`
- **Action**: Modified
- **Reason**: Add regression unit test for `labels.txt` in assets.
- **Changes**: Added `@Test fun testLabelsTxtFileInAssetsMatchesCanonicalOrder()`.
- **Verification**: Executed with `.\gradlew.bat testDebugUnitTest` (PASSED).

### 6. `training/scripts/01_prepare_coco_subset.py`
- **Action**: Modified & Repaired
- **Reason**: Default split counts were 2k/400/200; lacked finite coordinate checks and deterministic smoke manifest generation.
- **Changes**: Updated defaults to 4k train / 1k val / 1k test; added robust NaN/Inf checking, coordinate boundary clamping, and zero-area rejection in `coco_bbox_to_yolo`; automated generation of `manifests/smoke_manifest.txt` (200 deterministic images), `reports/dataset_summary.json`, and `reports/class_distribution.csv`.
- **Verification**: 38/38 pytest tests passed in 0.06s.

### 7. `training/scripts/02_validate_dataset.py`
- **Action**: Modified & Repaired
- **Reason**: Unconditional PIL import at top level crashed CLI `--help` on machines without Pillow.
- **Changes**: Wrapped Pillow import in `try...except ImportError` with graceful warning.
- **Verification**: CLI execution verified cleanly in `verify_training_readiness.py`.

### 8. `training/scripts/03_train.py`
- **Action**: Modified & Repaired
- **Reason**: Defaulted to 15 epochs; lacked deterministic smoke dataset YAML support.
- **Changes**: Added `--smoke_dataset_yaml` support, defaulted epochs to 50, added AdamW optimizer configuration and checkpoint SHA-256 calculation.
- **Verification**: CLI `--help` and configuration verified.

### 9. `training/scripts/05_export_tflite.py` & `training/scripts/06_export_parity_test.py`
- **Action**: Modified & Repaired
- **Reason**: Lacked 640×640 export support; raw TFLite anchors were compared against NMS PyTorch detections causing false parity discrepancy.
- **Changes**: Updated export to 640×640 resolution; added class-specific single-pass NMS to TFLite decoder for 1:1 comparable parity.
- **Verification**: AST syntax and arg parse validated.

### 10. `training/scripts/generate_colab_notebook.py` & `training/colab/beyond_sight_yolo_training.ipynb`
- **Action**: Modified & Synchronized
- **Reason**: Step 6.2 lacked explicit smoke manifest assertions; split counts were 500 instead of 1,000 for val/test.
- **Changes**: Updated split counts to 4k/1k/1k; added explicit assertion in Step 6.2 verifying exactly 200 unique training images loaded from `smoke_manifest.txt` with zero leakage into val/test; synchronized generator and notebook (35 cells, 20 code cells, 0 errors).
- **Verification**: AST parsed 20 code cells with 0 syntax errors.

### 11. `training/requirements.txt`
- **Action**: Modified
- **Reason**: Pinned reproducible dependency versions for Google Colab T4 GPU runtime.
- **Changes**: Pinned `ultralytics==8.3.0`, `pyyaml==6.0.2`, `Pillow==10.4.0`, `matplotlib==3.9.2`, `seaborn==0.13.2`, `pandas==2.2.3`, `requests==2.32.3`.
- **Verification**: Verified against Colab runtime specs.

### 12. `training/scripts/verify_training_readiness.py`
- **Action**: Created
- **Reason**: Automated 14-point pre-flight readiness verification suite.
- **Changes**: Validates all files, AST syntax, generator execution, YAML syntax, class consistency, script CLI help, bbox conversions, manifests, duplicate checks, hyperparams, checkpoint fixtures, export scripts, Android mappings, and pytest suite.
- **Verification**: 14/14 checks PASSED with exit code 0.
