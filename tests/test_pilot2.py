"""Pilot v2 (rules/pilot_v2.yaml) pure logic on made-up numbers: the claim sentence,
the label parts per recording segment and their merge (scripts/w2/pilot2_parts.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "w2"))
from pilot2_parts import merge_gt, parts_by_segment  # noqa: E402
from rules_pilot import claim_on_test  # noqa: E402

GOOD = {"ratio": 0.031, "ratio_hi": 0.04, "ap_all": 0.96, "ap_all_lo": 0.94,
        "ap26_all": 0.94, "ap_small": float("nan"), "n_small": 0,
        "per_camera_ratio": {"cam101": 0.02, "cam201": 0.05}}


def test_v2_sentence_and_the_same_checks():
    text, checks = claim_on_test(GOOD, v2=True)
    assert text == ("pilot-hour claim (v2): 96.9% fewer bytes than the camera at persons "
                    "AP >= 0.95")
    assert len(checks) == 5 and all(m for _, m in checks)   # 0 small -> not applicable
    assert claim_on_test({**GOOD, "ap_all": 0.949}, v2=True)[0] == "no claim"
    assert claim_on_test(GOOD)[0].startswith("pilot-hour claim: 96.9%")   # v1 unchanged


def test_parts_are_recording_segments_in_order():
    aliases = [f"{c}_{s}" for c in ("cam101", "cam201") for s in ("00", "01", "02")]
    got = parts_by_segment(aliases)
    assert [s for s, _ in got] == ["00", "01", "02"]
    assert got[1] == ("01", ["cam101_01", "cam201_01"])


def part(img_ids, n_boxes, **over):
    gt = {"images": [{"id": i, "group": f"v#{i}"} for i in img_ids],
          "annotations": [{"id": k + 1, "image_id": img_ids[0], "iscrowd": 0}
                          for k in range(n_boxes)],
          "categories": [{"id": 1, "name": "person"}], "category_scheme": "index1",
          "detector": {"imgsz": 1280, "weights_sha256": "ab"},
          "pseudo_label": {"hi": 0.5, "lo": 0.25}, "provenance": {"m": str(img_ids)}}
    return {**gt, **over}


def test_merge_keeps_image_ids_and_renumbers_boxes():
    gt = merge_gt([part([3, 4], 2), part([1, 2], 3)])
    assert [im["id"] for im in gt["images"]] == [1, 2, 3, 4]
    assert [a["id"] for a in gt["annotations"]] == [1, 2, 3, 4, 5]
    assert [a["image_id"] for a in gt["annotations"]] == [3, 3, 1, 1, 1]
    assert gt["detector"]["imgsz"] == 1280 and len(gt["provenance"]) == 2


def test_merge_refuses_mixed_settings_or_overlapping_images():
    with pytest.raises(ValueError):
        merge_gt([part([1], 1), part([2], 1, detector={"imgsz": 640})])
    with pytest.raises(ValueError):
        merge_gt([part([1, 2], 1), part([2, 3], 1)])
    with pytest.raises(ValueError):
        merge_gt([])
