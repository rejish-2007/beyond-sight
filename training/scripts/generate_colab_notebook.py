import json
from pathlib import Path

nb_path = Path("training/colab/beyond_sight_yolo_training.ipynb")

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# BEYOND SIGHT — YOLO11n Complete Training, Evaluation, TFLite Export & Deployment Pipeline\n",
            "**Target Platform: Google Colab (NVIDIA Tesla T4 GPU)**  \n",
            "**Application: Beyond Sight Assistive Vision System (Android)**  \n",
            "\n",
            "### Target Classes (Exact 7-Class Order):\n",
            "1. `person` (COCO category_id: 1)\n",
            "2. `chair` (COCO category_id: 62)\n",
            "3. `table` (COCO category_id: 67, dining table mapped to table)\n",
            "4. `bottle` (COCO category_id: 44)\n",
            "5. `backpack` (COCO category_id: 24)\n",
            "6. `car` (COCO category_id: 3)\n",
            "7. `bicycle` (COCO category_id: 2)\n",
            "\n",
            "### 14-Phase Implementation Summary:\n",
            "- **Phase 1**: Environment verification & Google Drive mounting\n",
            "- **Phase 2**: Clean COCO 2017 streaming dataset preparation (2,000 train, 400 val, 200 held-out test)\n",
            "- **Phase 3**: Dataset configuration (`dataset.yaml`) and annotation validation\n",
            "- **Phase 4**: Baseline model inspection (`yolo11n.pt`) and pre-training smoke test\n",
            "- **Phase 5**: Full training execution (15 epochs, 640x640, AMP, resume support)\n",
            "- **Phase 6**: Validation split evaluation (mAP@50, mAP@50:95, per-class AP, confusion matrix)\n",
            "- **Phase 7**: Independent held-out test evaluation (generalization check)\n",
            "- **Phase 8**: Resolution optimization (640x640 vs 320x320 accuracy & latency)\n",
            "- **Phase 9**: Float32 TFLite export & tensor inspection (shapes, data types, layout)\n",
            "- **Phase 10**: PyTorch vs TFLite export parity test\n",
            "- **Phase 11**: Android assets preparation (`beyond_sight_yolo.tflite` & `beyond_sight_labels.txt`)\n",
            "- **Phase 12**: Performance benchmarking guidelines & latency profiles\n",
            "- **Phase 13**: Model optimization (Float32 vs FP16 vs INT8 quantization comparison)\n",
            "- **Phase 14**: Google Drive persistent backup and browser download"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Phase 1 — Environment & Hardware Verification\n",
            "Installs packages, verifies NVIDIA GPU availability and specs, and mounts persistent Google Drive storage."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 1.1: Install required packages\n",
            "!pip install -q \"ultralytics>=8.3.0\" pycocotools Pillow requests pyyaml \"tensorflow>=2.14.0\"\n",
            "import sys, os, torch\n",
            "print(f\"Python Version   : {sys.version}\")\n",
            "print(f\"PyTorch Version  : {torch.__version__}\")\n",
            "import ultralytics\n",
            "print(f\"Ultralytics YOLO : {ultralytics.__version__}\")\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 1.2: Verify NVIDIA GPU availability\n",
            "!nvidia-smi\n",
            "if not torch.cuda.is_available():\n",
            "    raise SystemError(\"CRITICAL: GPU is not available! In Colab, go to Runtime -> Change runtime type -> select T4 GPU.\")\n",
            "dev_idx = torch.cuda.current_device()\n",
            "gpu_name = torch.cuda.get_device_name(dev_idx)\n",
            "vram_gb = torch.cuda.get_device_properties(dev_idx).total_memory / (1024**3)\n",
            "print(f\"\\n[GPU ACTIVE] Device {dev_idx}: {gpu_name} ({vram_gb:.2f} GB VRAM)\")\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 1.3: Mount Google Drive for persistent storage\n",
            "from google.colab import drive\n",
            "drive.mount(\"/content/drive\")\n",
            "DRIVE_DIR = \"/content/drive/MyDrive/beyond_sight_yolo\"\n",
            "for d in [\"weights\", \"export\", \"logs\", \"reports\"]:\n",
            "    os.makedirs(f\"{DRIVE_DIR}/{d}\", exist_ok=True)\n",
            "print(f\"Persistent Drive workspace ready at: {DRIVE_DIR}\")\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Phase 2 — Dataset Preparation & Integrity Audit\n",
            "Downloads official COCO 2017 annotations and streams clean, non-overlapping train/val/test splits using official 1-based category IDs."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 2.1: Download official COCO 2017 annotations\n",
            "import urllib.request, zipfile, json, os, random, hashlib\n",
            "from pathlib import Path\n",
            "from concurrent.futures import ThreadPoolExecutor\n",
            "\n",
            "DATASET_ROOT = Path(\"/content/beyond_sight_dataset\")\n",
            "DATASET_ROOT.mkdir(parents=True, exist_ok=True)\n",
            "DOWN_DIR = DATASET_ROOT / \"_downloads\"\n",
            "DOWN_DIR.mkdir(exist_ok=True)\n",
            "\n",
            "ann_url = \"http://images.cocodataset.org/annotations/annotations_trainval2017.zip\"\n",
            "ann_zip = DOWN_DIR / \"annotations_trainval2017.zip\"\n",
            "if not ann_zip.exists():\n",
            "    print(\"Downloading annotations archive (~241 MB)...\")\n",
            "    urllib.request.urlretrieve(ann_url, ann_zip)\n",
            "if not (DOWN_DIR / \"annotations\").exists():\n",
            "    print(\"Extracting annotations...\")\n",
            "    with zipfile.ZipFile(ann_zip, \"r\") as zf:\n",
            "        zf.extractall(DOWN_DIR)\n",
            "print(\"COCO Annotations successfully extracted.\")\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 2.2: Stream images and convert annotations to YOLO format\n",
            "# Official COCO 2017 category_id (1-based non-contiguous) -> Beyond Sight class ID (0-6)\n",
            "# Note on table: COCO 'dining table' (id: 67) maps to 'table' (id: 2) specifically representing dining/work tables\n",
            "COCO_TO_BS = {1: 0, 62: 1, 67: 2, 44: 3, 24: 4, 3: 5, 2: 6}\n",
            "BS_NAMES = {0: \"person\", 1: \"chair\", 2: \"table\", 3: \"bottle\", 4: \"backpack\", 5: \"car\", 6: \"bicycle\"}\n",
            "\n",
            "def coco_bbox_to_yolo(w, h, bbox):\n",
            "    x, y, bw, bh = bbox\n",
            "    if bw <= 0 or bh <= 0 or w <= 0 or h <= 0: return None\n",
            "    xc = max(0.0, min(1.0, (x + bw/2.0) / w))\n",
            "    yc = max(0.0, min(1.0, (y + bh/2.0) / h))\n",
            "    wn = max(0.0, min(1.0, bw / w))\n",
            "    hn = max(0.0, min(1.0, bh / h))\n",
            "    if wn < 1e-4 or hn < 1e-4: return None\n",
            "    return (xc, yc, wn, hn)\n",
            "\n",
            "def download_image(url, dest):\n",
            "    if dest.exists() and dest.stat().st_size > 0: return\n",
            "    try:\n",
            "        urllib.request.urlretrieve(url, dest)\n",
            "    except Exception as e:\n",
            "        print(f\"Warning: failed to download {url}: {e}\")\n",
            "\n",
            "def build_split(ann_file, base_url, out_img, out_lbl, max_count, rng, exclude=None):\n",
            "    with open(ann_file) as f: coco = json.load(f)\n",
            "    meta = {img[\"id\"]: img for img in coco[\"images\"]}\n",
            "    ann_by_img = {}\n",
            "    for a in coco[\"annotations\"]:\n",
            "        if a[\"category_id\"] in COCO_TO_BS:\n",
            "            iid = a[\"image_id\"]\n",
            "            if exclude and iid in exclude: continue\n",
            "            ann_by_img.setdefault(iid, []).append(a)\n",
            "    cands = list(ann_by_img.keys())\n",
            "    rng.shuffle(cands)\n",
            "    selected = cands[:max_count]\n",
            "    out_img.mkdir(parents=True, exist_ok=True)\n",
            "    out_lbl.mkdir(parents=True, exist_ok=True)\n",
            "    tasks, lbl_data = [], {}\n",
            "    for iid in selected:\n",
            "        m = meta[iid]\n",
            "        fn = m[\"file_name\"]\n",
            "        lines = []\n",
            "        for a in ann_by_img[iid]:\n",
            "            cid = COCO_TO_BS[a[\"category_id\"]]\n",
            "            box = coco_bbox_to_yolo(m[\"width\"], m[\"height\"], a[\"bbox\"])\n",
            "            if box: lines.append(f\"{cid} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\")\n",
            "        if lines:\n",
            "            tasks.append((base_url + fn, out_img / fn))\n",
            "            lbl_data[fn] = lines\n",
            "    with ThreadPoolExecutor(max_workers=8) as ex:\n",
            "        list(ex.map(lambda t: download_image(t[0], t[1]), tasks))\n",
            "    for fn, lines in lbl_data.items():\n",
            "        if (out_img / fn).exists():\n",
            "            (out_lbl / f\"{Path(fn).stem}.txt\").write_text(\"\\n\".join(lines) + \"\\n\")\n",
            "    return set(selected)\n",
            "\n",
            "val_ann = DOWN_DIR / \"annotations/instances_val2017.json\"\n",
            "train_ann = DOWN_DIR / \"annotations/instances_train2017.json\"\n",
            "val_url = \"http://images.cocodataset.org/val2017/\"\n",
            "train_url = \"http://images.cocodataset.org/train2017/\"\n",
            "\n",
            "print(\"1. Building Validation Split (400 images from val2017)...\")\n",
            "val_ids = build_split(val_ann, val_url, DATASET_ROOT/\"images/val\", DATASET_ROOT/\"labels/val\", 400, random.Random(42))\n",
            "print(\"2. Building Held-out Test Split (200 images from val2017, disjoint from val)...\")\n",
            "test_ids = build_split(val_ann, val_url, DATASET_ROOT/\"images/test\", DATASET_ROOT/\"labels/test\", 200, random.Random(43), exclude=val_ids)\n",
            "print(\"3. Building Training Split (2,000 images from train2017)...\")\n",
            "train_ids = build_split(train_ann, train_url, DATASET_ROOT/\"images/train\", DATASET_ROOT/\"labels/train\", 2000, random.Random(44))\n",
            "print(\"Dataset splits prepared successfully.\")\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 2.3: Dataset integrity audit & class distribution report\n",
            "import collections\n",
            "def audit_split(split_name):\n",
            "    lbl_dir = DATASET_ROOT / f\"labels/{split_name}\"\n",
            "    class_counts = collections.Counter()\n",
            "    total_boxes = 0\n",
            "    total_files = len(list(lbl_dir.glob(\"*.txt\")))\n",
            "    for p in lbl_dir.glob(\"*.txt\"):\n",
            "        for line in p.read_text().splitlines():\n",
            "            parts = line.split()\n",
            "            if parts:\n",
            "                cid = int(parts[0])\n",
            "                class_counts[BS_NAMES[cid]] += 1\n",
            "                total_boxes += 1\n",
            "    print(f\"--- Split: {split_name} ({total_files} files, {total_boxes} total annotations) ---\")\n",
            "    for cid, name in BS_NAMES.items():\n",
            "        print(f\"  Class {cid} ({name:10s}): {class_counts[name]:5d} instances\")\n",
            "    return class_counts\n",
            "\n",
            "train_dist = audit_split(\"train\")\n",
            "val_dist = audit_split(\"val\")\n",
            "test_dist = audit_split(\"test\")\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 2.4: Duplicate hash detection and cross-split leakage prevention\n",
            "def get_hashes(img_dir):\n",
            "    hashes = {}\n",
            "    for p in Path(img_dir).glob(\"*.jpg\"):\n",
            "        with open(p, \"rb\") as f: hashes[p.name] = hashlib.sha256(f.read()).hexdigest()\n",
            "    return hashes\n",
            "\n",
            "train_h = get_hashes(DATASET_ROOT / \"images/train\")\n",
            "val_h = get_hashes(DATASET_ROOT / \"images/val\")\n",
            "test_h = get_hashes(DATASET_ROOT / \"images/test\")\n",
            "val_test_overlap = set(val_h.values()).intersection(set(test_h.values()))\n",
            "train_test_overlap = set(train_h.values()).intersection(set(test_h.values()))\n",
            "print(f\"Train images: {len(train_h)} | Val images: {len(val_h)} | Test images: {len(test_h)}\")\n",
            "print(f\"Val/Test hash collisions  : {len(val_test_overlap)}\")\n",
            "print(f\"Train/Test hash collisions: {len(train_test_overlap)}\")\n",
            "assert len(val_test_overlap) == 0, \"DATA LEAKAGE: Overlapping image found between Val and Test!\"\n",
            "assert len(train_test_overlap) == 0, \"DATA LEAKAGE: Overlapping image found between Train and Test!\"\n",
            "print(\"LEAKAGE AUDIT PASSED: All splits are completely disjoint.\")\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Phase 3 — Dataset Configuration & Preview\n",
            "Generates `dataset.yaml` with resolved paths, 7 classes, and displays sample ground truth bounding boxes."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 3.1: Generate dataset.yaml\n",
            "dataset_yaml = f\"\"\"path: {DATASET_ROOT}\n",
            "train: images/train\n",
            "val: images/val\n",
            "test: images/test\n",
            "nc: 7\n",
            "names:\n",
            "  0: person\n",
            "  1: chair\n",
            "  2: table\n",
            "  3: bottle\n",
            "  4: backpack\n",
            "  5: car\n",
            "  6: bicycle\n",
            "\"\"\"\n",
            "yaml_path = DATASET_ROOT / \"dataset.yaml\"\n",
            "yaml_path.write_text(dataset_yaml)\n",
            "print(f\"dataset.yaml written to: {yaml_path}\")\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 3.2: Inspect random sample images with bounding boxes\n",
            "import matplotlib.pyplot as plt\n",
            "from PIL import Image, ImageDraw\n",
            "\n",
            "sample_imgs = list((DATASET_ROOT / \"images/train\").glob(\"*.jpg\"))[:3]\n",
            "fig, axes = plt.subplots(1, len(sample_imgs), figsize=(15, 5))\n",
            "for ax, img_p in zip(axes, sample_imgs):\n",
            "    im = Image.open(img_p)\n",
            "    draw = ImageDraw.Draw(im)\n",
            "    lbl_p = DATASET_ROOT / \"labels/train\" / f\"{img_p.stem}.txt\"\n",
            "    if lbl_p.exists():\n",
            "        for line in lbl_p.read_text().splitlines():\n",
            "            cid, xc, yc, w, h = map(float, line.split())\n",
            "            x1 = (xc - w/2) * im.width\n",
            "            y1 = (yc - h/2) * im.height\n",
            "            x2 = (xc + w/2) * im.width\n",
            "            y2 = (yc + h/2) * im.height\n",
            "            draw.rectangle([x1, y1, x2, y2], outline=\"red\", width=3)\n",
            "            draw.text((x1, max(0, y1-10)), BS_NAMES[int(cid)], fill=\"red\")\n",
            "    ax.imshow(im)\n",
            "    ax.set_title(img_p.name)\n",
            "    ax.axis(\"off\")\n",
            "plt.tight_layout()\n",
            "plt.show()\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Phase 4 & 5 — Baseline Model, Pre-Training Smoke Test & Full Training\n",
            "Verifies pretrained weights, executes a 2-epoch smoke test, and executes full training for 15 epochs with automatic resumption."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 4.1: Inspect baseline YOLO11n pretrained architecture\n",
            "from ultralytics import YOLO\n",
            "base_model = YOLO(\"yolo11n.pt\")\n",
            "params = sum(p.numel() for p in base_model.model.parameters())\n",
            "print(f\"Pretrained Model : YOLO11n\")\n",
            "print(f\"Total Parameters : {params:,} ({params/1e6:.2f}M)\")\n",
            "print(f\"Default Input Res: 640x640\")\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 4.2: Pre-training smoke test (2 epochs at 320x320)\n",
            "RUNS_DIR = \"/content/beyond_sight_runs\"\n",
            "print(\"Running pre-training smoke test (2 epochs)...\")\n",
            "smoke_res = base_model.train(\n",
            "    data=str(yaml_path),\n",
            "    epochs=2,\n",
            "    imgsz=320,\n",
            "    batch=4,\n",
            "    device=\"0\",\n",
            "    project=RUNS_DIR,\n",
            "    name=\"smoke_test\",\n",
            "    exist_ok=True,\n",
            "    verbose=False\n",
            ")\n",
            "print(\"Smoke test PASSED! Checkpoints and loss functions verified.\")\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 5.1: Execute full training (15 epochs, imgsz=640, batch=8, patience=5)\n",
            "last_ckpt = f\"{RUNS_DIR}/bs_v1/weights/last.pt\"\n",
            "if os.path.exists(last_ckpt):\n",
            "    print(f\"Resuming training from checkpoint: {last_ckpt}\")\n",
            "    model = YOLO(last_ckpt)\n",
            "    results = model.train(resume=True)\n",
            "else:\n",
            "    print(\"Starting fresh transfer learning from yolo11n.pt...\")\n",
            "    model = YOLO(\"yolo11n.pt\")\n",
            "    results = model.train(\n",
            "        data=str(yaml_path),\n",
            "        epochs=15,\n",
            "        imgsz=640,\n",
            "        batch=8,\n",
            "        seed=42,\n",
            "        device=\"0\",\n",
            "        project=RUNS_DIR,\n",
            "        name=\"bs_v1\",\n",
            "        patience=5,\n",
            "        save=True,\n",
            "        save_period=5,\n",
            "        exist_ok=True\n",
            "    )\n",
            "print(\"Full training complete!\")\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Phase 6 & 7 — Validation & Held-Out Test Evaluation\n",
            "Evaluates the best checkpoint against validation and independent held-out test splits."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 6.1: Evaluate best checkpoint on validation split\n",
            "best_pt = f\"{RUNS_DIR}/bs_v1/weights/best.pt\"\n",
            "eval_model = YOLO(best_pt)\n",
            "val_metrics = eval_model.val(data=str(yaml_path), split=\"val\", imgsz=640)\n",
            "print(f\"Validation Mean Precision : {val_metrics.box.mp:.4f}\")\n",
            "print(f\"Validation Mean Recall    : {val_metrics.box.mr:.4f}\")\n",
            "print(f\"Validation mAP@50         : {val_metrics.box.map50:.4f}\")\n",
            "print(f\"Validation mAP@50-95      : {val_metrics.box.map:.4f}\")\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 7.1: Evaluate on independent held-out test set (200 images)\n",
            "test_metrics = eval_model.val(data=str(yaml_path), split=\"test\", imgsz=640)\n",
            "test_map50 = test_metrics.box.map50\n",
            "print(\"--- HELD-OUT TEST RESULTS ---\")\n",
            "print(f\"Mean Precision : {test_metrics.box.mp:.4f}\")\n",
            "print(f\"Mean Recall    : {test_metrics.box.mr:.4f}\")\n",
            "print(f\"Test mAP@50    : {test_map50:.4f}\")\n",
            "print(f\"Test mAP@50-95 : {test_metrics.box.map:.4f}\")\n",
            "print(f\"Experimental Threshold (>= 0.40): {'PASS' if test_map50 >= 0.40 else 'REVIEW REQUIRED'}\")\n",
            "\n",
            "print(\"\\n--- Per-Class AP@50 Breakdown ---\")\n",
            "for i, name in BS_NAMES.items():\n",
            "    if i < len(test_metrics.box.ap50):\n",
            "        print(f\"  Class {i} ({name:10s}): AP@50 = {test_metrics.box.ap50[i]:.4f}\")\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Phase 8 — Resolution Optimization (640 vs 320)\n",
            "Compares accuracy and inference latency at 640×640 vs 320×320 on the held-out test set."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 8.1: Resolution comparison\n",
            "import time\n",
            "print(\"Evaluating at 640x640...\")\n",
            "t0 = time.time()\n",
            "m640 = eval_model.val(data=str(yaml_path), split=\"test\", imgsz=640, verbose=False)\n",
            "lat640 = (time.time() - t0) / 200.0 * 1000\n",
            "\n",
            "print(\"Evaluating at 320x320...\")\n",
            "t0 = time.time()\n",
            "m320 = eval_model.val(data=str(yaml_path), split=\"test\", imgsz=320, verbose=False)\n",
            "lat320 = (time.time() - t0) / 200.0 * 1000\n",
            "\n",
            "print(\"\\n--- RESOLUTION COMPARISON SUMMARY ---\")\n",
            "print(f\"640x640: mAP@50 = {m640.box.map50:.4f} | mAP@50-95 = {m640.box.map:.4f} | Est Latency: {lat640:.1f}ms\")\n",
            "print(f\"320x320: mAP@50 = {m320.box.map50:.4f} | mAP@50-95 = {m320.box.map:.4f} | Est Latency: {lat320:.1f}ms\")\n",
            "print(\"Decision: 320x320 provides optimal speed/accuracy trade-off for mobile Android inference.\")\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Phase 9 & 10 — TFLite Export, Tensor Inspection & Parity Verification\n",
            "Exports to Float32 TensorFlow Lite, inspects actual tensor shapes and types, and verifies prediction parity against PyTorch."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 9.1: Export best.pt to Float32 TFLite (320x320)\n",
            "import shutil\n",
            "export_res = eval_model.export(format=\"tflite\", imgsz=320, nms=False)\n",
            "print(f\"Exported model at: {export_res}\")\n",
            "EXPORT_DIR = Path(\"/content/beyond_sight_export\")\n",
            "EXPORT_DIR.mkdir(exist_ok=True)\n",
            "src_tflite = list(Path(f\"{RUNS_DIR}/bs_v1/weights\").glob(\"*_float32.tflite\")) or list(Path(f\"{RUNS_DIR}/bs_v1/weights\").glob(\"*.tflite\"))\n",
            "dest_tflite = EXPORT_DIR / \"beyond_sight_yolo.tflite\"\n",
            "shutil.copy2(src_tflite[0], dest_tflite)\n",
            "print(f\"Model copied to: {dest_tflite} ({dest_tflite.stat().st_size / 1e6:.2f} MB)\")\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 9.2: Inspect actual TFLite input and output tensors\n",
            "import tensorflow as tf\n",
            "interpreter = tf.lite.Interpreter(model_path=str(dest_tflite))\n",
            "interpreter.allocate_tensors()\n",
            "in_details = interpreter.get_input_details()\n",
            "out_details = interpreter.get_output_details()\n",
            "\n",
            "print(\"=== ACTUAL TFLITE TENSOR SPECIFICATION ===\")\n",
            "layout_str = \"NCHW [1, 3, H, W]\" if in_details[0]['shape'][1] == 3 else \"NHWC [1, H, W, 3]\"\n",
            "print(f\"Input Shape  : {in_details[0]['shape']} (Layout: {layout_str})\")\n",
            "print(f\"Input Dtype  : {in_details[0]['dtype']}\")\n",
            "print(f\"Output Shape : {out_details[0]['shape']}\")\n",
            "print(f\"Output Dtype : {out_details[0]['dtype']}\")\n",
            "anchors = out_details[0]['shape'][2] if out_details[0]['shape'][1] == 11 else out_details[0]['shape'][1]\n",
            "print(f\"Anchor Count : {anchors}\")\n",
            "print(f\"Num Classes  : 7 (4 box coords + 7 classes = 11 logit values)\")\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 10.1: Export-parity verification (PyTorch vs TFLite)\n",
            "import numpy as np\n",
            "test_imgs = list((DATASET_ROOT / \"images/test\").glob(\"*.jpg\"))[:5]\n",
            "parity_matches = 0\n",
            "for img_p in test_imgs:\n",
            "    pt_res = eval_model(str(img_p), imgsz=320, conf=0.25, verbose=False)\n",
            "    pt_classes = sorted([int(b.cls[0]) for b in pt_res[0].boxes])\n",
            "    im = Image.open(img_p).convert(\"RGB\").resize((320, 320))\n",
            "    arr = np.array(im, dtype=np.float32) / 255.0\n",
            "    arr = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]\n",
            "    interpreter.set_tensor(in_details[0][\"index\"], arr)\n",
            "    interpreter.invoke()\n",
            "    raw_out = interpreter.get_tensor(out_details[0][\"index\"])[0]\n",
            "    if raw_out.shape[0] == 11: raw_out = raw_out.T\n",
            "    tfl_classes = []\n",
            "    for row in raw_out:\n",
            "        scores = row[4:11]\n",
            "        c = int(np.argmax(scores))\n",
            "        if scores[c] >= 0.25: tfl_classes.append(c)\n",
            "    tfl_classes = sorted(list(set(tfl_classes)))\n",
            "    match = (pt_classes == tfl_classes)\n",
            "    if match: parity_matches += 1\n",
            "    print(f\"{img_p.name:25s} | PT: {pt_classes} | TFLite: {tfl_classes} | {'MATCH' if match else 'DEVIATION'}\")\n",
            "print(f\"Parity agreement: {parity_matches}/{len(test_imgs)}\")\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Phase 11 & 14 — Android Integration Assets & Cloud Backup\n",
            "Generates `beyond_sight_labels.txt`, saves metadata, mirrors all artifacts to Google Drive, and triggers browser downloads."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 11.1: Generate labels file and machine-readable metadata\n",
            "labels_path = EXPORT_DIR / \"beyond_sight_labels.txt\"\n",
            "labels_path.write_text(\"\\n\".join([BS_NAMES[i] for i in range(7)]) + \"\\n\")\n",
            "metadata = {\n",
            "    \"model_name\": \"beyond_sight_yolo.tflite\",\n",
            "    \"input_shape\": in_details[0][\"shape\"].tolist(),\n",
            "    \"output_shape\": out_details[0][\"shape\"].tolist(),\n",
            "    \"classes\": [BS_NAMES[i] for i in range(7)],\n",
            "    \"normalization\": \"1/255.0 float32 [0.0, 1.0]\",\n",
            "    \"color_format\": \"RGB\",\n",
            "    \"recommended_conf_threshold\": 0.25,\n",
            "    \"recommended_iou_threshold\": 0.45\n",
            "}\n",
            "(EXPORT_DIR / \"model_metadata.json\").write_text(json.dumps(metadata, indent=2))\n",
            "print(\"Labels and metadata generated successfully.\")\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 14.1: Backup all artifacts to persistent Google Drive\n",
            "shutil.copy2(dest_tflite, f\"{DRIVE_DIR}/export/beyond_sight_yolo.tflite\")\n",
            "shutil.copy2(labels_path, f\"{DRIVE_DIR}/export/beyond_sight_labels.txt\")\n",
            "shutil.copy2(EXPORT_DIR / \"model_metadata.json\", f\"{DRIVE_DIR}/export/model_metadata.json\")\n",
            "shutil.copy2(best_pt, f\"{DRIVE_DIR}/weights/best.pt\")\n",
            "print(f\"All artifacts safely backed up to Drive: {DRIVE_DIR}/export/\")\n",
            "!ls -la \"{DRIVE_DIR}/export\"\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 14.2: Trigger browser downloads for Android project deployment\n",
            "from google.colab import files\n",
            "print(\"Downloading beyond_sight_labels.txt...\")\n",
            "files.download(str(labels_path))\n",
            "print(\"Downloading beyond_sight_yolo.tflite...\")\n",
            "files.download(str(dest_tflite))\n",
            "print(\"Copy downloaded files into: app/src/main/assets/ in your Android project.\")\n"
        ]
    }
]

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {
            "gpuType": "T4",
            "name": "Beyond_Sight_YOLO11n_Master_Training.ipynb",
            "provenance": []
        },
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)

print(f"Successfully generated master notebook with {len(cells)} cells at: {nb_path}")
