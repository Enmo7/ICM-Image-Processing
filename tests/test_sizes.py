"""Size-bin boundaries: size_label() and pycocotools must agree on an object exactly on
the edge of a bin. pycocotools uses an inclusive upper bound, so without the EPS trick
in icm.sizes a 16x16 object (area 256) would be counted as tiny AND small."""
import math

from icm.evaluation import Evaluation
from icm.sizes import coco_area_ranges, size_label


def test_size_label_is_half_open():
    assert size_label(255.9) == "tiny"
    assert size_label(256) == "small"          # 16^2 belongs to the next bin
    assert size_label(1024) == "medium"        # 32^2 likewise
    assert size_label(9216) == "large"         # 96^2 likewise


def test_coco_ranges_end_just_below_the_next_bin():
    tiny_hi = coco_area_ranges()[1][1]
    assert 255.99 < tiny_hi < 256


def _gt_with_one_object(area_side):
    return {"images": [{"id": 1, "width": 640, "height": 480, "file_name": "1.png"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1,
                             "bbox": [10, 10, area_side, area_side],
                             "area": area_side * area_side, "iscrowd": 0}],
            "categories": [{"id": 1, "name": "object"}]}


def test_object_on_the_boundary_is_evaluated_in_exactly_one_bin():
    gt = _gt_with_one_object(16)                            # area 256 exactly
    det = [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 16, 16], "score": 0.9}]
    m = Evaluation(gt, det).metrics()
    assert math.isnan(m["AP_tiny"])                         # no tiny ground truth
    assert math.isclose(m["AP_small"], 1.0)
    assert math.isclose(m["AP_coco_small"], 1.0)
    assert math.isnan(m["AP_medium"])

    gt = _gt_with_one_object(32)                            # area 1024 exactly
    det = [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 32, 32], "score": 0.9}]
    m = Evaluation(gt, det).metrics()
    assert math.isnan(m["AP_small"]) and math.isnan(m["AP_coco_small"])
    assert math.isclose(m["AP_medium"], 1.0)
