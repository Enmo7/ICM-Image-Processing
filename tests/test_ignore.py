"""The ignore band: iscrowd=1 ground truth must count neither for nor against a codec.

Pseudo-labels with 0.25 <= score < 0.5 are stored as iscrowd=1. A detection on such a
box must not be a false positive, and missing it must not be a false negative."""
import math

from icm.evaluation import Evaluation
from synth import detections, make_gt


def _with_ignore_box(gt):
    """Add one iscrowd box per image, away from the real objects."""
    for im in gt["images"]:
        gt["annotations"].append({"id": len(gt["annotations"]) + 1,
                                  "image_id": im["id"], "category_id": 1,
                                  "bbox": [500, 300, 24, 24], "area": 576,
                                  "iscrowd": 1, "size": "ignored"})
    return gt


def test_missing_an_ignored_box_costs_nothing():
    gt = _with_ignore_box(make_gt())
    dets = [d for d in detections(gt) if d["bbox"][0] != 500]   # never detect it
    m = Evaluation(gt, dets).metrics()
    assert math.isclose(m["AP_all"], 1.0) and math.isclose(m["AR_small"], 1.0)


def test_detecting_an_ignored_box_is_not_a_false_positive():
    gt = _with_ignore_box(make_gt())
    dets = detections(gt)                        # includes a hit on the ignored box
    for d in dets:
        if d["bbox"][0] == 500:
            d["score"] = 0.99                    # ranked first: a FP here would hurt AP
    m = Evaluation(gt, dets).metrics()
    assert math.isclose(m["AP_all"], 1.0) and math.isclose(m["AP_small"], 1.0)


def test_a_real_false_positive_does_lower_ap():
    gt = make_gt()
    dets = detections(gt)
    dets.append({"image_id": 1, "category_id": 1, "bbox": [500, 300, 24, 24],
                 "score": 0.99})                 # same box, but no ignore region here
    assert Evaluation(gt, dets).metrics()["AP_all"] < 1.0
