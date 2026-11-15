"""The box readout behind the qualitative figure: size filter, IoU, and greedy matching.

A wrong match here would draw a missed object in green, so each rule is checked on boxes
small enough to verify by hand."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "report"))
from boxes import found, iou, small_boxes                      # noqa: E402


def gt(x, y, w, h, cls=1, crowd=0):
    return {"bbox": [x, y, w, h], "category_id": cls, "iscrowd": crowd, "image_id": 1}


def det(x, y, w, h, score, cls=1):
    return {"bbox": [x, y, w, h], "category_id": cls, "score": score}


def test_small_boxes_keeps_tiny_and_small_only():
    boxes = [gt(0, 0, 10, 10), gt(0, 0, 20, 20), gt(0, 0, 40, 40), gt(0, 0, 10, 10, crowd=1)]
    assert [g["bbox"][2] for g in small_boxes(boxes)] == [10, 20]


def test_iou_of_half_overlap():
    assert iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(50 / 150)
    assert iou([0, 0, 10, 10], [20, 20, 5, 5]) == 0.0


def test_found_needs_class_score_and_overlap():
    g = [gt(0, 0, 10, 10)]
    assert found(g, [det(0, 0, 10, 10, 0.9)], 0.25) == [True]
    assert found(g, [det(0, 0, 10, 10, 0.9, cls=2)], 0.25) == [False]
    assert found(g, [det(0, 0, 10, 10, 0.1)], 0.25) == [False]
    assert found(g, [det(6, 0, 10, 10, 0.9)], 0.25) == [False]     # IoU 0.25


def test_one_detection_finds_one_box():
    two = [gt(0, 0, 10, 10), gt(1, 0, 10, 10)]
    assert sum(found(two, [det(0, 0, 10, 10, 0.9)], 0.25)) == 1
