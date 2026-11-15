# Beyond Sight Dataset — Source and License Manifest
# Version: 2.0.0 | Date: 2026-10-27

## Summary

This manifest documents all dataset sources, licenses, splitting rules, and processing decisions for the Beyond Sight YOLO object detection pipeline.

---

## Dataset 1: COCO 2017 (Clean, Non-Contaminated Splits)

| Field | Value |
|---|---|
| **Name** | Microsoft COCO (Common Objects in Context) 2017 |
| **Version** | 2017 Release |
| **Source URL** | https://cocodataset.org/#download |
| **Annotations License** | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| **Image Copyright & Provenance** | The underlying images were sourced from Flickr by the COCO Consortium. The COCO Consortium does not own the copyright of the original photographs. Use of the images must comply with the Flickr Terms of Use and the individual licenses specified by their respective Flickr creators (which permitted Creative Commons distribution at time of curation). |
| **Attribution Required** | YES — Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014 |
| **Commercial Use** | Permitted with attribution for annotations; image usage subject to underlying Flickr CC licenses |
| **Canonical Classes (7)** | `person`, `chair`, `table` (COCO dining table), `bottle`, `backpack`, `car`, `bicycle` |
| **Training Split** | Exclusively drawn from COCO `train2017` subset (~2,000 images) via direct URL streaming (`http://images.cocodataset.org/train2017/<filename>`) |
| **Validation Split** | Exclusively drawn from COCO `val2017` (~400 images) |
| **Held-out Test Split** | Disjoint slice from COCO `val2017` (~200 images, verified `val_ids ∩ test_ids = ∅`) |
| **Data Leakage Check** | Automated SHA-256 cross-split collision check enforces zero identical or overlapping images |

### COCO Attribution Statement
> Lin, T.Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., Zitnick, C.L. (2014).
> "Microsoft COCO: Common Objects in Context." European Conference on Computer Vision (ECCV).
> Dataset licensed under CC BY 4.0: https://cocodataset.org

---

## Dataset 2: Open Images v7 (BLOCKED)

| Field | Value |
|---|---|
| **Name** | Open Images Dataset v7 |
| **Source URL** | https://storage.googleapis.com/openimages/web/index.html |
| **Status** | **BLOCKED** |
| **Reason** | Download requires multi-gigabyte metadata parsing; individual image licenses vary by original Flickr uploader. Per-class license verification has not been completed. |
| **Action Required** | Complete manual license audit before unblocking. |

---

## Dataset 3: User-Captured Assistive Images (OPTIONAL / PLANNED)

| Field | Value |
|---|---|
| **Source** | On-device photos captured directly through Beyond Sight app |
| **Status** | PLANNED (Future fine-tuning) |
| **Privacy Rule** | Private images must never be uploaded to external third-party cloud services without explicit user consent. Training must occur locally or in a private, encrypted storage bucket. |
| **Advantage** | Captures real-world egocentric perspective, waist-level angles, and typical indoor obstacles. |

---

## Processing and Coordinate Conventions

1. **Bounding Box Normalization**:
   YOLO format: `<class_id> <x_center> <y_center> <width> <height>`
   - `x_center = (x_min + width / 2) / image_width`
   - `y_center = (y_min + height / 2) / image_height`
   - `width = width / image_width`
   - `height = height / image_height`
   - Coordinates are clamped to `[0.0, 1.0]`. Degenerate boxes (`width < 1e-4` or `height < 1e-4`) are discarded.

2. **Empty Label Strategy**:
   Images without target classes are excluded from the initial detector experiment to focus learning capacity on the 7 canonical classes.
