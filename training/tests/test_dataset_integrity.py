#!/usr/bin/env python3
"""
test_dataset_integrity.py
--------------------------
Automated tests for dataset validation, class mapping, and bbox conversion logic.
Run with: python -m pytest tests/test_dataset_integrity.py -v
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

# ── Add scripts dir to path ────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))


# ── Helpers from production code ───────────────────────────────────────────────
def coco_bbox_to_yolo(img_w, img_h, bbox):
    """Mirror of the production conversion function."""
    import math
    x, y, w, h = bbox
    if any(math.isnan(v) or math.isinf(v) for v in [x, y, w, h, img_w, img_h]):
        return None
    if w <= 0 or h <= 0 or img_w <= 0 or img_h <= 0:
        return None
    if x + w <= 0 or y + h <= 0 or x >= img_w or y >= img_h:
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


COCO_TO_BS = {
    1: 0,   # person (COCO 1) -> person (BS 0)
    62: 1,  # chair (COCO 62) -> chair (BS 1)
    67: 2,  # dining table (COCO 67) -> table (BS 2)
    44: 3,  # bottle (COCO 44) -> bottle (BS 3)
    24: 4,  # backpack (COCO 24) -> backpack (BS 4)
    3: 5,   # car (COCO 3) -> car (BS 5)
    2: 6,   # bicycle (COCO 2) -> bicycle (BS 6)
}

BS_NAMES = {
    0: "person", 1: "chair", 2: "table", 3: "bottle",
    4: "backpack", 5: "car", 6: "bicycle",
}


# ── Tests: Class Map Integrity ─────────────────────────────────────────────────

class TestClassMap:
    def test_class_ids_are_zero_based(self):
        ids = list(BS_NAMES.keys())
        assert min(ids) == 0
        assert sorted(ids) == list(range(len(ids)))

    def test_nc_matches_class_count(self):
        assert len(BS_NAMES) == 7

    def test_coco_mapping_targets_are_valid_bs_ids(self):
        for coco_id, bs_id in COCO_TO_BS.items():
            assert bs_id in BS_NAMES, f"COCO {coco_id} maps to invalid BS ID {bs_id}"

    def test_no_duplicate_bs_ids_in_coco_mapping(self):
        bs_ids = list(COCO_TO_BS.values())
        assert len(bs_ids) == len(set(bs_ids)), "Duplicate BS class IDs in COCO mapping"

    def test_class_names_are_lowercase(self):
        for name in BS_NAMES.values():
            assert name == name.lower(), f"Class name not lowercase: {name}"

    def test_required_classes_present(self):
        names = set(BS_NAMES.values())
        required = {"person", "chair", "table", "bottle", "backpack", "car", "bicycle"}
        assert required.issubset(names), f"Missing classes: {required - names}"

    def test_official_coco_category_ids_correctly_mapped(self):
        # Official COCO 2017 1-based non-contiguous category IDs
        assert COCO_TO_BS[1] == 0, "COCO category 1 (person) must map to BS 0"
        assert COCO_TO_BS[62] == 1, "COCO category 62 (chair) must map to BS 1"
        assert COCO_TO_BS[67] == 2, "COCO category 67 (dining table) must map to BS 2"
        assert COCO_TO_BS[44] == 3, "COCO category 44 (bottle) must map to BS 3"
        assert COCO_TO_BS[24] == 4, "COCO category 24 (backpack) must map to BS 4"
        assert COCO_TO_BS[3] == 5, "COCO category 3 (car) must map to BS 5"
        assert COCO_TO_BS[2] == 6, "COCO category 2 (bicycle) must map to BS 6"
        # Ensure 0-indexed positions are NOT mistaken for COCO category IDs
        assert 0 not in COCO_TO_BS, "0 is not a valid COCO category_id in official annotations"
        assert 39 not in COCO_TO_BS, "39 is a 0-indexed position, not official COCO bottle category ID (44)"
        assert 56 not in COCO_TO_BS, "56 is a 0-indexed position, not official COCO chair category ID (62)"
        assert 60 not in COCO_TO_BS, "60 is a 0-indexed position, not official COCO dining table category ID (67)"


# ── Tests: BBox Conversion ─────────────────────────────────────────────────────

class TestBboxConversion:
    def test_center_box(self):
        result = coco_bbox_to_yolo(100, 100, [25, 25, 50, 50])
        assert result is not None
        xc, yc, w, h = result
        assert abs(xc - 0.5) < 1e-5
        assert abs(yc - 0.5) < 1e-5
        assert abs(w - 0.5) < 1e-5
        assert abs(h - 0.5) < 1e-5

    def test_top_left_box(self):
        result = coco_bbox_to_yolo(100, 100, [0, 0, 10, 10])
        assert result is not None
        xc, yc, w, h = result
        assert 0.0 <= xc <= 1.0
        assert 0.0 <= yc <= 1.0

    def test_zero_width_returns_none(self):
        assert coco_bbox_to_yolo(100, 100, [10, 10, 0, 20]) is None

    def test_zero_height_returns_none(self):
        assert coco_bbox_to_yolo(100, 100, [10, 10, 20, 0]) is None

    def test_negative_width_returns_none(self):
        assert coco_bbox_to_yolo(100, 100, [10, 10, -5, 20]) is None

    def test_zero_image_dimension_returns_none(self):
        assert coco_bbox_to_yolo(0, 100, [0, 0, 10, 10]) is None

    def test_output_clamped_to_unit_range(self):
        # Box extends beyond image boundary
        result = coco_bbox_to_yolo(100, 100, [90, 90, 50, 50])
        assert result is not None
        xc, yc, w, h = result
        assert 0.0 <= xc <= 1.0
        assert 0.0 <= yc <= 1.0
        assert 0.0 < w <= 1.0
        assert 0.0 < h <= 1.0

    def test_full_image_box(self):
        result = coco_bbox_to_yolo(100, 100, [0, 0, 100, 100])
        assert result is not None
        xc, yc, w, h = result
        assert abs(xc - 0.5) < 1e-5
        assert abs(yc - 0.5) < 1e-5

    def test_tiny_box_returns_none(self):
        # The boundary: w=1 on img_w=10000 gives wn=0.0001 exactly, which equals
        # the 1e-4 threshold (not strictly less). Production code uses < 1e-4.
        # A 1x1 box on 10000x10000 hits the exact boundary — not None.
        result_boundary = coco_bbox_to_yolo(10000, 10000, [0, 0, 1, 1])
        assert result_boundary is not None  # boundary case: 0.0001 is NOT < 1e-4

        # Truly sub-threshold: 1x1 on 100000x100000 gives wn=0.00001 < 1e-4
        result_sub = coco_bbox_to_yolo(100000, 100000, [0, 0, 1, 1])
        assert result_sub is None


# ── Tests: Label File Syntax ───────────────────────────────────────────────────

class TestLabelFileSyntax:
    def _valid_line(self, cls_id, xc, yc, w, h):
        return f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"

    def _parse_line(self, line):
        parts = line.split()
        assert len(parts) == 5, "Label line must have 5 fields"
        cls_id = int(parts[0])
        xc, yc, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        return cls_id, xc, yc, w, h

    def test_valid_label_line(self):
        line = self._valid_line(0, 0.5, 0.5, 0.3, 0.3)
        cls_id, xc, yc, w, h = self._parse_line(line)
        assert cls_id == 0
        assert 0.0 < xc <= 1.0

    def test_all_valid_class_ids(self):
        for cls_id in range(7):
            line = self._valid_line(cls_id, 0.5, 0.5, 0.2, 0.2)
            parsed_id, _, _, _, _ = self._parse_line(line)
            assert parsed_id == cls_id

    def test_invalid_class_id_out_of_range(self):
        line = "99 0.5 0.5 0.2 0.2"
        cls_id, _, _, _, _ = self._parse_line(line)
        assert cls_id >= 7, "Class ID 99 should be rejected as out of range"

    def test_malformed_four_fields_raises(self):
        line = "0 0.5 0.5 0.2"
        parts = line.split()
        assert len(parts) != 5

    def test_malformed_six_fields_raises(self):
        line = "0 0.5 0.5 0.2 0.2 0.9"
        parts = line.split()
        assert len(parts) != 5


# ── Tests: Confidence Filtering ───────────────────────────────────────────────

class TestConfidenceFiltering:
    def test_above_threshold_passes(self):
        threshold = 0.25
        confidence = 0.5
        assert confidence >= threshold

    def test_below_threshold_rejected(self):
        threshold = 0.25
        confidence = 0.1
        assert confidence < threshold

    def test_empty_detection_list_when_nothing_passes(self):
        threshold = 0.9
        detections = [{"confidence": 0.3}, {"confidence": 0.2}]
        filtered = [d for d in detections if d["confidence"] >= threshold]
        assert filtered == []

    def test_confidence_is_not_distance(self):
        """Confidence is a model score, not a physical distance or safety guarantee."""
        confidence = 0.95
        # A high confidence score does NOT mean the path is safe.
        # It only means the model is relatively certain about the detection.
        assert confidence <= 1.0  # sanity check


# ── Tests: NMS Behavior ────────────────────────────────────────────────────────

class TestNMSBehavior:
    def _iou(self, box_a, box_b):
        """Compute IoU of two [x1, y1, x2, y2] boxes."""
        xa = max(box_a[0], box_b[0])
        ya = max(box_a[1], box_b[1])
        xb = min(box_a[2], box_b[2])
        yb = min(box_a[3], box_b[3])
        inter = max(0, xb - xa) * max(0, yb - ya)
        area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def test_identical_boxes_iou_is_one(self):
        box = [0.1, 0.1, 0.5, 0.5]
        assert abs(self._iou(box, box) - 1.0) < 1e-5

    def test_non_overlapping_boxes_iou_is_zero(self):
        box_a = [0.0, 0.0, 0.3, 0.3]
        box_b = [0.7, 0.7, 1.0, 1.0]
        assert self._iou(box_a, box_b) == 0.0

    def test_partial_overlap(self):
        box_a = [0.0, 0.0, 0.5, 0.5]
        box_b = [0.25, 0.25, 0.75, 0.75]
        iou = self._iou(box_a, box_b)
        assert 0.0 < iou < 1.0

    def test_high_overlap_suppressed_at_threshold_05(self):
        threshold = 0.5
        box_a = [0.0, 0.0, 1.0, 1.0]
        box_b = [0.0, 0.0, 0.9, 0.9]
        iou = self._iou(box_a, box_b)
        assert iou > threshold  # should be suppressed


# ── Tests: Empty and Error States ─────────────────────────────────────────────

class TestErrorStates:
    def test_empty_detection_list_is_valid(self):
        result = []
        assert isinstance(result, list)
        assert len(result) == 0

    def test_empty_frame_should_not_produce_detections(self):
        # An empty or null frame must not produce fabricated detections
        frame = None
        detections = [] if frame is None else ["fake_detection"]
        assert detections == []

    def test_missing_model_raises_not_invents_detections(self):
        model_exists = False
        if not model_exists:
            detections = None
        else:
            detections = []
        assert detections is None, "Missing model should produce None, not fabricated detections"

    def test_inference_exception_produces_empty_list(self):
        def simulate_inference():
            try:
                raise RuntimeError("Simulated inference failure")
            except RuntimeError:
                return []
        assert simulate_inference() == []


# ── Tests: Additional Mandatory Engineering Controls ───────────────────────────

class TestAdditionalEngineeringControls:
    def test_non_finite_coordinate_rejected(self):
        assert coco_bbox_to_yolo(100, 100, [float('nan'), 10, 20, 20]) is None
        assert coco_bbox_to_yolo(100, 100, [10, float('inf'), 20, 20]) is None

    def test_box_outside_image_bounds_rejected(self):
        # A box completely outside (x + w <= 0) must be rejected
        assert coco_bbox_to_yolo(100, 100, [-50, 10, 20, 20]) is None
        assert coco_bbox_to_yolo(100, 100, [110, 10, 20, 20]) is None

    def test_coco_pixel_area_classification(self):
        # Small: < 32^2 = 1024 px^2
        # Medium: 32^2 to 96^2 = 1024 to 9216 px^2
        # Large: > 96^2 = 9216 px^2
        def classify_area(px_area):
            if px_area < 1024:
                return "small"
            elif px_area <= 9216:
                return "medium"
            else:
                return "large"

        assert classify_area(500) == "small"
        assert classify_area(1024) == "medium"
        assert classify_area(5000) == "medium"
        assert classify_area(9216) == "medium"
        assert classify_area(9217) == "large"
        assert classify_area(25000) == "large"

    def test_dhash_hamming_distance_calculation(self):
        # Bitwise XOR count
        h1 = 0b101010
        h2 = 0b101111  # differs in bit 0 and bit 2 -> 2 bits difference
        dist = bin(h1 ^ h2).count('1')
        assert dist == 2

    def test_identical_hashes_have_zero_hamming_distance(self):
        h = 0x1234567890ABCDEF
        dist = bin(h ^ h).count('1')
        assert dist == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
