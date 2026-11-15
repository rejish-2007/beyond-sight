import json
from pathlib import Path

nb_path = Path("training/colab/beyond_sight_yolo_training.ipynb")

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# BEYOND SIGHT — YOLO11n Cloud Training, Evaluation & Benchmarking Pipeline\n",
            "**Target Platform: Google Colab (NVIDIA Tesla T4 GPU)**  \n",
            "**Project: Beyond Sight Assistive Vision System (Android)**  \n",
            "**Model Architecture: YOLO11n (2.6M parameters)**  \n",
            "\n",
            "### Canonical 7-Class Order & Official COCO Category Mapping:\n",
            "| App ID | Class Name | Official COCO Category ID | Scope & Documentation |\n",
            "|:---:|:---:|:---:|---|\n",
            "| 0 | `person` | 1 | Pedestrians, seated people, children, full/partial views |\n",
            "| 1 | `chair` | 62 | Armchairs, office chairs, dining chairs |\n",
            "| 2 | `table` | 67 | **COCO dining table**: Specifically dining tables/desks; does NOT cover low ledges or arbitrary floors |\n",
            "| 3 | `bottle` | 44 | Water bottles, beverage bottles (does NOT automatically include beverage cans) |\n",
            "| 4 | `backpack` | 24 | School bags, travel rucksacks, daypacks |\n",
            "| 5 | `car` | 3 | Sedans, hatchbacks, passenger vehicles, SUVs |\n",
            "| 6 | `bicycle` | 2 | Road bikes, commuter bikes, mountain bicycles |\n",
            "\n",
            "### Pipeline Stages:\n",
            "- **Stage 1**: Environment verification, pinned dependencies & Google Drive mounting (`/content/drive/MyDrive/BEYOND_SIGHT_YOLO/`)\n",
            "- **Stage 2**: Clean COCO 2017 streaming dataset preparation & licensing provenance (2,000 train, 400 val, 200 held-out test)\n",
            "- **Stage 3**: Dataset configuration (`dataset.yaml`) and annotation validation\n",
            "- **Stage 4**: Baseline model inspection (`yolo11n.pt`) and pre-training smoke test (2 epochs)\n",
            "- **Stage 5**: Full YOLO11n training (15 epochs, imgsz=640, batch=8, patience=5, AMP, Cosine LR, resume support)\n",
            "- **Stage 6**: Training completion verification (`best.pt`, `last.pt`, `results.csv`, optimizer inspection)\n",
            "- **Stage 7**: Validation split evaluation (mAP@50, mAP@50:95, per-class AP, confusion matrix)\n",
            "- **Stage 8**: Independent held-out test evaluation (generalization check, review threshold $\\ge 0.40$)\n",
            "- **Stage 9**: 640 vs 320 resolution evaluation (accuracy & latency trade-off)\n",
            "- **Stage 10**: Persistent Google Drive artifact backup (`BEYOND_SIGHT_YOLO/`)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Stage 1 — Environment & Hardware Verification\n",
            "Installs exact tested package versions, verifies NVIDIA GPU availability and specs, and mounts persistent Google Drive storage."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 1.1: Install exact tested package versions\n",
            "!pip install -q \"ultralytics==8.3.0\" \"pycocotools==2.0.7\" \"tensorflow==2.16.1\" \"pillow==10.4.0\" \"pyyaml==6.0.2\" \"requests==2.32.3\"\n",
            "import sys, os, torch\n",
            "import torchvision\n",
            "import ultralytics\n",
            "import tensorflow as tf\n",
            "import pycocotools\n",
            "\n",
            "print(f\"Python Version       : {sys.version.split()[0]}\")\n",
            "print(f\"PyTorch Version      : {torch.__version__}\")\n",
            "print(f\"Torchvision Version  : {torchvision.__version__}\")\n",
            "print(f\"Ultralytics Version  : {ultralytics.__version__}\")\n",
            "print(f\"TensorFlow Version   : {tf.__version__}\")\n",
            "print(f\"Pycocotools Version  : {pycocotools.__version__}\")\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 1.2: Verify NVIDIA GPU availability and CUDA configuration\n",
            "!nvidia-smi\n",
            "if not torch.cuda.is_available():\n",
            "    raise SystemError(\"CRITICAL: GPU is not available! In Colab, go to Runtime -> Change runtime type -> select T4 GPU.\")\n",
            "dev_idx = torch.cuda.current_device()\n",
            "gpu_name = torch.cuda.get_device_name(dev_idx)\n",
            "vram_gb = torch.cuda.get_device_properties(dev_idx).total_memory / (1024**3)\n",
            "print(f\"\\n[GPU ACTIVE] Device {dev_idx}: {gpu_name} ({vram_gb:.2f} GB VRAM)\")\n",
            "print(f\"CUDA Version: {torch.version.cuda}\")\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 1.3: Mount Google Drive and prepare persistent BEYOND_SIGHT_YOLO directory\n",
            "from google.colab import drive\n",
            "drive.mount(\"/content/drive\")\n",
            "DRIVE_DIR = \"/content/drive/MyDrive/BEYOND_SIGHT_YOLO\"\n",
            "for d in [\"weights\", \"logs\", \"reports\", \"plots\"]:\n",
            "    os.makedirs(f\"{DRIVE_DIR}/{d}\", exist_ok=True)\n",
            "print(f\"Persistent Drive workspace ready at: {DRIVE_DIR}\")\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Stage 2 — Dataset Preparation & Licensing Provenance\n",
            "Downloads official COCO 2017 annotations and streams clean, non-overlapping train/val/test splits using official 1-based category IDs.\n",
            "\n",
            "**Licensing & Copyright Provenance**:\n",
            "- Annotations, metadata, and dataset curation: Licensed under Creative Commons Attribution 4.0 International (CC BY 4.0) by the COCO Consortium (Lin et al., ECCV 2014).\n",
            "- Underlying Photographic Images: Sourced from Flickr by the dataset creators. The COCO Consortium does not own image copyright; use of images complies with Flickr Terms of Use and respective Flickr authors' Creative Commons licenses."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 2.1: Download official COCO 2017 annotations archive\n",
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
            "    print(\"Downloading official annotations archive (~241 MB)...\")\n",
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
            "# Step 2.2: Stream images and convert annotations using official COCO category IDs\n",
            "# Official COCO 2017 category_id (1-based non-contiguous) -> Beyond Sight class ID (0-6)\n",
            "# Note: COCO 'dining table' (id: 67) maps to 'table' (id: 2) specifically for dining/work tables\n",
            "# Note: COCO 'bottle' (id: 44) maps to 'bottle' (id: 3) and does not automatically include cans\n",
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
            "print(\"Dataset splits downloaded and converted successfully.\")\n"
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
            "## Stage 3 — Dataset Configuration & Preview\n",
            "Generates `dataset.yaml` with resolved paths, 7 classes, and visual preview of ground truth annotations."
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
            "# Step 3.2: Inspect sample images with ground truth labels\n",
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
            "## Stage 4 & 5 — Baseline Model, Smoke Test Verification & Full YOLO11n Training\n",
            "Loads `yolo11n.pt`, runs an 8-point smoke test gate, and executes full 15-epoch training with checkpoint resumption."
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
            "# Step 4.2: Pre-training smoke test execution & 8-point verification\n",
            "RUNS_DIR = \"/content/beyond_sight_runs\"\n",
            "print(\"1. Confirming GPU allocation before smoke test...\")\n",
            "assert torch.cuda.is_available(), \"GPU is not available for smoke test!\"\n",
            "\n",
            "print(\"2. Loading pretrained YOLO11n for smoke test...\")\n",
            "smoke_model = YOLO(\"yolo11n.pt\")\n",
            "\n",
            "print(\"3. Executing 2-epoch smoke test at 640x640 (batch=8)...\")\n",
            "smoke_res = smoke_model.train(\n",
            "    data=str(yaml_path),\n",
            "    epochs=2,\n",
            "    imgsz=640,\n",
            "    batch=8,\n",
            "    device=\"0\",\n",
            "    project=RUNS_DIR,\n",
            "    name=\"smoke_test\",\n",
            "    exist_ok=True,\n",
            "    verbose=True\n",
            ")\n",
            "\n",
            "# 4. Confirm loss values are finite\n",
            "smoke_csv = Path(RUNS_DIR) / \"smoke_test/results.csv\"\n",
            "assert smoke_csv.exists(), \"Smoke test results.csv missing!\"\n",
            "import pandas as pd\n",
            "df_smoke = pd.read_csv(smoke_csv)\n",
            "df_smoke.columns = [c.strip() for c in df_smoke.columns]\n",
            "box_loss = df_smoke[\"train/box_loss\"].iloc[-1]\n",
            "assert not pd.isna(box_loss) and box_loss > 0 and box_loss < 100.0, f\"Non-finite loss detected: {box_loss}\"\n",
            "print(f\"4. Confirmed finite loss values (box_loss: {box_loss:.4f})\")\n",
            "\n",
            "# 5. Confirm checkpoint creation and file size\n",
            "smoke_last_pt = Path(RUNS_DIR) / \"smoke_test/weights/last.pt\"\n",
            "assert smoke_last_pt.exists() and smoke_last_pt.stat().st_size > 1_000_000, \"Smoke checkpoint missing or corrupt!\"\n",
            "print(f\"5. Smoke checkpoint verified: {smoke_last_pt} ({smoke_last_pt.stat().st_size / 1e6:.2f} MB)\")\n",
            "\n",
            "# 6. Reopen and verify checkpoint reload integrity\n",
            "reloaded_smoke = YOLO(str(smoke_last_pt))\n",
            "assert reloaded_smoke.model is not None, \"Failed to reload smoke test checkpoint!\"\n",
            "print(\"6. Checkpoint successfully reloaded and verified.\")\n",
            "print(\"7. Smoke test results CSV confirmed.\")\n",
            "print(\"8. All 8 smoke test gates PASSED! Pipeline is ready for full training.\")\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 5.1: Execute full training (15 epochs, imgsz=640, batch=8, patience=5)\n",
            "last_ckpt = f\"{RUNS_DIR}/beyond_sight_yolo11n_v1/weights/last.pt\"\n",
            "drive_ckpt = f\"{DRIVE_DIR}/weights/last.pt\"\n",
            "\n",
            "# Restore from Drive if Colab was disconnected\n",
            "if not os.path.exists(last_ckpt) and os.path.exists(drive_ckpt):\n",
            "    import shutil\n",
            "    os.makedirs(f\"{RUNS_DIR}/beyond_sight_yolo11n_v1/weights\", exist_ok=True)\n",
            "    shutil.copy2(drive_ckpt, last_ckpt)\n",
            "    print(f\"Restored checkpoint from Drive: {last_ckpt}\")\n",
            "\n",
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
            "        name=\"beyond_sight_yolo11n_v1\",\n",
            "        patience=5,\n",
            "        amp=True,\n",
            "        cos_lr=True,\n",
            "        save=True,\n",
            "        save_period=5,\n",
            "        exist_ok=True\n",
            "    )\n",
            "\n",
            "# Record the optimizer actually selected by Ultralytics\n",
            "args_yaml_path = Path(RUNS_DIR) / \"beyond_sight_yolo11n_v1/args.yaml\"\n",
            "if args_yaml_path.exists():\n",
            "    import yaml\n",
            "    with open(args_yaml_path) as f:\n",
            "        args_data = yaml.safe_load(f)\n",
            "    print(f\"Optimizer actually selected by Ultralytics: {args_data.get('optimizer', 'auto')}\")\n",
            "print(\"Full training complete!\")\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Stage 6 — Training Completion & Checkpoint Verification\n",
            "Verifies `best.pt`, `last.pt`, parses `results.csv`, and displays training and validation loss curves."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 6.1: Verify checkpoints and display training curves\n",
            "best_pt = f\"{RUNS_DIR}/beyond_sight_yolo11n_v1/weights/best.pt\"\n",
            "last_pt = f\"{RUNS_DIR}/beyond_sight_yolo11n_v1/weights/last.pt\"\n",
            "assert os.path.exists(best_pt), f\"CRITICAL: best.pt not found at {best_pt}\"\n",
            "assert os.path.exists(last_pt), f\"CRITICAL: last.pt not found at {last_pt}\"\n",
            "print(f\"[VERIFIED] best.pt : {best_pt} ({os.path.getsize(best_pt)/1e6:.2f} MB)\")\n",
            "print(f\"[VERIFIED] last.pt : {last_pt} ({os.path.getsize(last_pt)/1e6:.2f} MB)\")\n",
            "\n",
            "results_png = f\"{RUNS_DIR}/beyond_sight_yolo11n_v1/results.png\"\n",
            "if os.path.exists(results_png):\n",
            "    plt.figure(figsize=(12, 8))\n",
            "    plt.imshow(Image.open(results_png))\n",
            "    plt.title(\"YOLO11n Training and Validation Curves\")\n",
            "    plt.axis(\"off\")\n",
            "    plt.show()\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Stage 7 & 8 — Validation Split & Held-Out Test Split Evaluation\n",
            "Evaluates `best.pt` on the 400-image validation split and independent 200-image held-out test split."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 7.1: Evaluate on validation split (400 images)\n",
            "eval_model = YOLO(best_pt)\n",
            "val_metrics = eval_model.val(data=str(yaml_path), split=\"val\", imgsz=640)\n",
            "print(\"=== VALIDATION RESULTS ===\")\n",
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
            "# Step 8.1: Evaluate on independent held-out test set (200 images)\n",
            "test_metrics = eval_model.val(data=str(yaml_path), split=\"test\", imgsz=640)\n",
            "test_map50 = test_metrics.box.map50\n",
            "print(\"=== HELD-OUT TEST RESULTS ===\")\n",
            "print(f\"Mean Precision : {test_metrics.box.mp:.4f}\")\n",
            "print(f\"Mean Recall    : {test_metrics.box.mr:.4f}\")\n",
            "print(f\"Test mAP@50    : {test_map50:.4f}\")\n",
            "print(f\"Test mAP@50-95 : {test_metrics.box.map:.4f}\")\n",
            "print(f\"Experimental Threshold (>= 0.40): {'PASS' if test_map50 >= 0.40 else 'REVIEW REQUIRED'}\")\n",
            "\n",
            "print(\"\\n--- Per-Class AP@50 Breakdown ---\")\n",
            "for i, name in BS_NAMES.items():\n",
            "    if i < len(test_metrics.box.ap50):\n",
            "        print(f\"  Class {i} ({name:10s}): AP@50 = {test_metrics.box.ap50[i]:.4f}\")\n",
            "\n",
            "conf_matrix = f\"{RUNS_DIR}/beyond_sight_yolo11n_v1/confusion_matrix.png\"\n",
            "if os.path.exists(conf_matrix):\n",
            "    plt.figure(figsize=(8, 8))\n",
            "    plt.imshow(Image.open(conf_matrix))\n",
            "    plt.title(\"Confusion Matrix\")\n",
            "    plt.axis(\"off\")\n",
            "    plt.show()\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Stage 9 — 640 vs 320 Resolution Evaluation\n",
            "Compares accuracy and inference latency at 640×640 vs 320×320 on the held-out test set."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 9.1: Resolution comparison on held-out test split\n",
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
            "print(\"Trade-off documented: 320x320 provides mobile inference speed for Android deployment.\")\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Stage 10 — Persistent Google Drive Artifact Backup\n",
            "Mirrors checkpoints, results, metrics, configuration, and logs to `/content/drive/MyDrive/BEYOND_SIGHT_YOLO/`."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 10.1: Mirror all training artifacts to Google Drive BEYOND_SIGHT_YOLO directory\n",
            "import shutil\n",
            "shutil.copy2(best_pt, f\"{DRIVE_DIR}/weights/best.pt\")\n",
            "shutil.copy2(last_pt, f\"{DRIVE_DIR}/weights/last.pt\")\n",
            "shutil.copy2(yaml_path, f\"{DRIVE_DIR}/dataset.yaml\")\n",
            "\n",
            "run_dir = Path(f\"{RUNS_DIR}/beyond_sight_yolo11n_v1\")\n",
            "for fname in [\"results.csv\", \"results.png\", \"confusion_matrix.png\", \"args.yaml\"]:\n",
            "    fpath = run_dir / fname\n",
            "    if fpath.exists():\n",
            "        shutil.copy2(fpath, f\"{DRIVE_DIR}/reports/{fname}\")\n",
            "\n",
            "print(f\"[BACKUP COMPLETE] All training artifacts safely persisted to: {DRIVE_DIR}\")\n",
            "!ls -la \"{DRIVE_DIR}/weights\"\n",
            "!ls -la \"{DRIVE_DIR}/reports\"\n"
        ]
    }
]

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {
            "gpuType": "T4",
            "name": "Beyond_Sight_YOLO11n_Cloud_Training.ipynb",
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

print(f"Successfully generated master training execution notebook with {len(cells)} cells at: {nb_path}")
