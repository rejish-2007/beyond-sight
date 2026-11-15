#!/usr/bin/env python3
"""
01_prepare_coco_subset.py
--------------------------
Downloads a clean, non-contaminated COCO 2017 subset for Beyond Sight:
  - Training images: exclusively from COCO train2017 (http://images.cocodataset.org/train2017/<filename>)
  - Validation images: exclusively from COCO val2017 (http://images.cocodataset.org/val2017/<filename>)
  - Held-out test images: disjoint slice from COCO val2017 (verified zero overlap with validation)

Direct individual image download is supported, avoiding the need to download the full 18 GB train2017.zip!

Usage:
    python scripts/01_prepare_coco_subset.py \
        --output_dir /content/beyond_sight_dataset \
        --max_train_images 2000 \
        --max_val_images 400 \
        --max_test_images 200
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

# Canonical class map: Official COCO 2017 category_id (1-based non-contiguous) -> Beyond Sight class ID
COCO_TO_BS = {
    1:  0,   # person (COCO 1) -> person (BS 0)
    62: 1,   # chair (COCO 62) -> chair (BS 1)
    67: 2,   # dining table (COCO 67) -> table (BS 2) [Specifically dining tables/desks]
    44: 3,   # bottle (COCO 44) -> bottle (BS 3)
    24: 4,   # backpack (COCO 24) -> backpack (BS 4)
    3:  5,   # car (COCO 3) -> car (BS 5)
    2:  6,   # bicycle (COCO 2) -> bicycle (BS 6)
}

BS_NAMES = {
    0: "person",
    1: "chair",
    2: "table",
    3: "bottle",
    4: "backpack",
    5: "car",
    6: "bicycle",
}

COCO_URLS = {
    "val_ann": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
    "train_img_base": "http://images.cocodataset.org/train2017/",
    "val_img_base": "http://images.cocodataset.org/val2017/",
}


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    urllib.request.urlretrieve(url, dest)


def extract_zip(zip_path: Path, dest_dir: Path) -> None:
    print(f"  [EXTRACT] {zip_path.name} -> {dest_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)


def coco_bbox_to_yolo(img_w: int, img_h: int, bbox) -> tuple:
    x, y, w, h = bbox
    if w <= 0 or h <= 0 or img_w <= 0 or img_h <= 0:
        return None
    xc = (x + w / 2) / img_w
    yc = (y + h / 2) / img_h
    wn = w / img_w
    hn = h / img_h
    xc = max(0.0, min(1.0, xc))
    yc = max(0.0, min(1.0, yc))
    wn = max(0.0, min(1.0, wn))
    hn = max(0.0, min(1.0, hn))
    if wn < 1e-4 or hn < 1e-4:
        return None
    return (xc, yc, wn, hn)


def sha256(filepath: Path) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def process_and_download_split(
    ann_path: Path,
    img_base_url: str,
    out_img_dir: Path,
    out_lbl_dir: Path,
    max_images: int,
    rng: random.Random,
    exclude_image_ids: set = None
) -> tuple:
    print(f"\n  [LOADING ANNOTATIONS] {ann_path}")
    with open(ann_path) as f:
        coco = json.load(f)

    img_meta = {img["id"]: img for img in coco["images"]}
    ann_by_img = {}
    for ann in coco["annotations"]:
        cat_id = ann["category_id"]
        if cat_id not in COCO_TO_BS:
            continue
        img_id = ann["image_id"]
        if exclude_image_ids and img_id in exclude_image_ids:
            continue
        ann_by_img.setdefault(img_id, []).append(ann)

    candidate_ids = list(ann_by_img.keys())
    rng.shuffle(candidate_ids)
    selected_ids = candidate_ids[:max_images]
    print(f"  Selected {len(selected_ids)} images out of {len(candidate_ids)} eligible candidates.")

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    download_tasks = []
    labels_to_write = {}
    stats = {
        "selected": len(selected_ids),
        "written": 0,
        "annotations": 0,
        "per_class": {v: 0 for v in BS_NAMES.values()},
        "image_hashes": {}
    }

    for img_id in selected_ids:
        meta = img_meta[img_id]
        filename = meta["file_name"]
        w, h = meta["width"], meta["height"]

        lines = []
        for ann in ann_by_img[img_id]:
            bs_cls = COCO_TO_BS[ann["category_id"]]
            box = coco_bbox_to_yolo(w, h, ann["bbox"])
            if box is None:
                continue
            lines.append(f"{bs_cls} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}")
            stats["per_class"][BS_NAMES[bs_cls]] += 1
            stats["annotations"] += 1

        if not lines:
            continue

        target_img_path = out_img_dir / filename
        target_url = img_base_url + filename
        download_tasks.append((target_url, target_img_path))
        labels_to_write[filename] = (out_lbl_dir / f"{Path(filename).stem}.txt", lines)

    print(f"  Downloading {len(download_tasks)} images in parallel (threads=8)...")
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(download_file, url, path) for url, path in download_tasks]
        for f in futures:
            f.result()

    # Write labels & compute hashes
    for filename, (lbl_path, lines) in labels_to_write.items():
        img_path = out_img_dir / filename
        if img_path.exists() and img_path.stat().st_size > 0:
            lbl_path.write_text("\n".join(lines) + "\n")
            stats["written"] += 1
            stats["image_hashes"][filename] = sha256(img_path)

    return stats, set(selected_ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="/content/beyond_sight_dataset")
    parser.add_argument("--max_train_images", type=int, default=2000)
    parser.add_argument("--max_val_images", type=int, default=400)
    parser.add_argument("--max_test_images", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = Path(args.output_dir)
    download_dir = out / "_downloads"
    download_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download official COCO annotations
    ann_zip = download_dir / "annotations_trainval2017.zip"
    if not ann_zip.exists():
        print(f"  [DOWNLOAD] COCO trainval2017 annotations...")
        urllib.request.urlretrieve(COCO_URLS["val_ann"], ann_zip)
    ann_dir = download_dir / "annotations"
    if not ann_dir.exists():
        extract_zip(ann_zip, download_dir)

    train_ann = ann_dir / "instances_train2017.json"
    val_ann = ann_dir / "instances_val2017.json"

    rng_train = random.Random(args.seed)
    rng_val = random.Random(args.seed + 10)
    rng_test = random.Random(args.seed + 20)

    # 2. Validation set from val2017
    print("\n=== [1/3] Building Validation Set (from COCO val2017) ===")
    val_stats, val_ids = process_and_download_split(
        ann_path=val_ann,
        img_base_url=COCO_URLS["val_img_base"],
        out_img_dir=out / "images" / "val",
        out_lbl_dir=out / "labels" / "val",
        max_images=args.max_val_images,
        rng=rng_val
    )

    # 3. Held-out test set from val2017 (strictly disjoint from validation)
    print("\n=== [2/3] Building Held-Out Test Set (from COCO val2017, disjoint from val) ===")
    test_stats, test_ids = process_and_download_split(
        ann_path=val_ann,
        img_base_url=COCO_URLS["val_img_base"],
        out_img_dir=out / "images" / "test",
        out_lbl_dir=out / "labels" / "test",
        max_images=args.max_test_images,
        rng=rng_test,
        exclude_image_ids=val_ids
    )

    # Assert zero overlap between val and test
    overlap = val_ids.intersection(test_ids)
    assert len(overlap) == 0, f"Critical contamination: {len(overlap)} overlapping images between val and test!"

    # 4. Training set from train2017 (completely distinct dataset split)
    print("\n=== [3/3] Building Training Set (from COCO train2017) ===")
    train_stats, train_ids = process_and_download_split(
        ann_path=train_ann,
        img_base_url=COCO_URLS["train_img_base"],
        out_img_dir=out / "images" / "train",
        out_lbl_dir=out / "labels" / "train",
        max_images=args.max_train_images,
        rng=rng_train
    )

    # Cross-split duplicate hash check
    print("\n=== Cross-Split Hash Verification ===")
    train_hashes = set(train_stats["image_hashes"].values())
    val_hashes = set(val_stats["image_hashes"].values())
    test_hashes = set(test_stats["image_hashes"].values())

    tv_overlap = train_hashes.intersection(val_hashes)
    tt_overlap = train_hashes.intersection(test_hashes)
    vt_overlap = val_hashes.intersection(test_hashes)

    print(f"  Train/Val duplicate hash collisions: {len(tv_overlap)}")
    print(f"  Train/Test duplicate hash collisions: {len(tt_overlap)}")
    print(f"  Val/Test duplicate hash collisions: {len(vt_overlap)}")
    assert len(vt_overlap) == 0, "Duplicate image found between Val and Test!"

    # Write dataset.yaml
    dataset_yaml = f"""# Beyond Sight Dataset - Auto-generated (Clean splits: train2017 / val2017 / test)
path: {str(out.resolve())}
train: images/train
val: images/val
test: images/test

nc: 7

names:
  0: person
  1: chair
  2: table
  3: bottle
  4: backpack
  5: car
  6: bicycle

source: COCO 2017 (train2017 subset for train, val2017 for val, disjoint val2017 for test)
license: CC BY 4.0
seed: {args.seed}
"""
    (out / "dataset.yaml").write_text(dataset_yaml)

    # Save summary report
    (out / "reports").mkdir(exist_ok=True)
    summary = {
        "seed": args.seed,
        "train": {
            "source": "COCO train2017",
            "images": train_stats["written"],
            "annotations": train_stats["annotations"],
            "per_class": train_stats["per_class"]
        },
        "val": {
            "source": "COCO val2017",
            "images": val_stats["written"],
            "annotations": val_stats["annotations"],
            "per_class": val_stats["per_class"]
        },
        "test": {
            "source": "COCO val2017 (held-out disjoint)",
            "images": test_stats["written"],
            "annotations": test_stats["annotations"],
            "per_class": test_stats["per_class"]
        },
        "leakage_check": {
            "val_test_id_overlap": len(overlap),
            "val_test_hash_overlap": len(vt_overlap)
        }
    }
    (out / "reports" / "dataset_stats.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== Dataset Preparation Complete (Clean & Verified) ===")
    print(f"  Train images : {train_stats['written']}")
    print(f"  Val images   : {val_stats['written']}")
    print(f"  Test images  : {test_stats['written']}")
    print(f"  dataset.yaml written to: {out / 'dataset.yaml'}")


if __name__ == "__main__":
    main()
