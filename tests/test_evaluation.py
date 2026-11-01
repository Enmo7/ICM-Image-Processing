"""Evaluation and resampling checked against synthetic data with known AP values."""
import math

from icm.evaluation import Evaluation
from synth import detections, make_gt


def test_perfect_detections_give_ap_one_in_every_bin():
    gt = make_gt()
    m = Evaluation(gt, detections(gt)).metrics()
    for b in ("all", "tiny", "small", "coco_small", "medium", "large"):
        assert math.isclose(m[f"AP_{b}"], 1.0), (b, m[f"AP_{b}"])


def test_missing_tiny_objects_only_hurt_tiny_bins():
    gt = make_gt()
    m = Evaluation(gt, detections(gt, drop_sizes=("tiny",))).metrics()
    assert m["AP_tiny"] == 0.0
    assert math.isclose(m["AP_small"], 1.0)        # small excludes tiny
    assert m["AP_coco_small"] < 1.0                 # COCO small includes tiny
    assert math.isclose(m["AP_large"], 1.0)


def test_no_detections_is_zero_not_a_crash():
    m = Evaluation(make_gt(), []).metrics()
    assert m["AP_all"] == 0.0


def test_resample_with_every_image_once_equals_full_metrics():
    gt = make_gt()
    ev = Evaluation(gt, detections(gt, drop_images=(1, 2, 3)))
    full = ev.metrics()
    same = ev.metrics(positions=range(len(ev.img_ids)))
    for key in ("AP_all", "AP_tiny", "AR_large"):
        assert math.isclose(full[key], same[key]), key


def test_resampled_subset_equals_a_fresh_evaluation_of_that_subset():
    # Mixed hits and misses with varied scores, so AP is neither 0 nor 1.
    gt = make_gt(30)
    dets = detections(gt, drop_images=(2, 5, 9))
    for i, d in enumerate(dets):
        d["score"] = 0.3 + (i * 37 % 60) / 100
    subset = [1, 2, 3, 5, 8, 9, 13, 21]
    ev = Evaluation(gt, dets)
    fresh = Evaluation(gt, dets, img_ids=subset).metrics()
    drawn = ev.metrics(positions=[ev.img_ids.index(i) for i in subset])
    for key in ("AP_all", "AP_tiny", "AP50_small", "AR_medium"):
        assert math.isclose(fresh[key], drawn[key], abs_tol=1e-12), key


def test_resample_only_drawing_missed_images_gives_zero():
    gt = make_gt()
    ev = Evaluation(gt, detections(gt, drop_images=(1,)))
    pos_of_image_1 = ev.img_ids.index(1)
    m = ev.metrics(positions=[pos_of_image_1] * 5, area_labels=["tiny"])
    assert m["AP_tiny"] == 0.0
    assert "AP_large" not in m                      # only the requested bin computed


def test_split_keeps_only_those_images_in_order():
    from icm.coco_io import load_gt
    from icm.runs import image_ids
    gt = make_gt(4)
    for im, split in zip(gt["images"], ["train", "test", "train", "test"]):
        im["split"] = split
    coco = load_gt(gt)
    assert image_ids(coco, "test") == [2, 4]
    assert image_ids(coco) == [1, 2, 3, 4]


def test_filter_gt_keeps_images_with_a_confident_box_of_the_bins():
    import sys
    sys.path.insert(0, "scripts")
    from filter_gt import filter_gt
    gt = make_gt(3)
    for a in gt["annotations"]:
        if a["size"] == "tiny" and a["image_id"] == 2:
            a["iscrowd"] = 1                    # an ignored box does not count
    gt["annotations"] = [a for a in gt["annotations"]
                         if not (a["size"] == "tiny" and a["image_id"] == 3)]
    assert [im["id"] for im in filter_gt(gt, ["tiny"])["images"]] == [1]


def test_detections_outside_a_filtered_gt_are_ignored():
    gt = make_gt(4)
    dets = detections(gt)
    gt["images"] = gt["images"][:2]
    gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] <= 2]
    assert math.isclose(Evaluation(gt, dets).metrics()["AP_all"], 1.0)
