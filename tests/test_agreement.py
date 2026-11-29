"""Agreement between two detector outputs (icm/agreement.py)."""
import pytest

from icm.agreement import f1, small_recall, score


def det(c, x, y, w, h, s=0.9):
    return {"category_id": c, "bbox": [x, y, w, h], "score": s}


BIG = det(1, 0, 0, 100, 100)
SMALL = det(3, 200, 200, 20, 20)


def test_identical_outputs_agree_fully():
    assert f1([BIG, SMALL], [BIG, SMALL]) == 1.0
    assert small_recall([BIG, SMALL], [BIG, SMALL]) == 1.0


def test_nothing_on_either_side_is_full_agreement():
    assert f1([], []) == 1.0
    assert small_recall([], []) == 1.0


def test_low_scores_are_ignored():
    assert f1([BIG], [BIG, det(2, 300, 300, 50, 50, s=0.1)]) == 1.0


def test_wrong_class_does_not_match():
    assert f1([BIG], [det(2, 0, 0, 100, 100)]) == 0.0


def test_shifted_box_below_iou_does_not_match():
    assert f1([BIG], [det(1, 60, 60, 100, 100)]) == 0.0          # IoU about 0.09


def test_one_decoded_box_matches_one_reference_box():
    # two references, one decoded box: tp 1, F1 = 2 / 3
    assert f1([BIG, det(1, 2, 2, 100, 100, s=0.8)], [BIG]) == pytest.approx(2 / 3)


def test_lost_small_object_lowers_only_the_small_criterion():
    ref, dec = [BIG, SMALL], [BIG]
    assert small_recall(ref, dec) == 0.0
    assert score(ref, dec, "all") == pytest.approx(2 / 3)
    assert score(ref, dec, "small") == 0.0


def test_unknown_criterion_is_an_error():
    with pytest.raises(ValueError):
        score([BIG], [BIG], "psnr")
