"""rules/video_w2.yaml q1 / q2 as code (scripts/w2/rules_w2.py), made-up numbers only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "w2"))
from rules_w2 import q1, q2                                     # noqa: E402

NAN = float("nan")


def q1_numbers(**kw):
    n = {"all_bd": -20.0, "all_hi": -5.0, "all_lo": -30.0, "loco": [-15.0] * 10,
         "small_hi": 5.0, "small_lo": -20.0, "y26_bd": -12.0, "hik_bd": -8.0,
         "helmet_labels": 10, "helmet_hi": None}
    return {**n, **kw}


def test_q1_adopts_when_every_criterion_is_met():
    decision, adopt, drop = q1(q1_numbers())
    assert decision == "ADOPT ROI" and all(m for _, m in adopt)
    assert len(adopt) == 5                         # < 30 helmet boxes: no helmet check


def test_q1_one_missed_criterion_is_inconclusive_with_plain_default():
    for bad in ({"all_bd": -9.0}, {"all_hi": 0.5}, {"loco": [-1.0] * 6 + [1.0] * 4},
                {"small_hi": 10.0}, {"y26_bd": 0.1}, {"hik_bd": NAN}):
        decision, _, _ = q1(q1_numbers(**bad))
        assert decision.startswith("INCONCLUSIVE") and "plain hevc_nvenc" in decision


def test_q1_drop_wins_and_needs_a_lower_bound_above_threshold():
    assert q1(q1_numbers(all_lo=0.1, all_bd=5.0, all_hi=9.0))[0] == "DROP ROI"
    assert q1(q1_numbers(small_lo=10.5, small_hi=30.0))[0] == "DROP ROI"
    assert q1(q1_numbers(small_lo=10.0, small_hi=30.0))[0].startswith("INCONCLUSIVE")
    assert not q1(q1_numbers(all_lo=NAN))[0] == "DROP ROI"


def test_q1_helmet_check_applies_from_30_boxes():
    _, adopt, _ = q1(q1_numbers(helmet_labels=30, helmet_hi=12.0))
    assert len(adopt) == 6 and not adopt[-1][1]
    assert q1(q1_numbers(helmet_labels=30, helmet_hi=12.0))[0].startswith("INCONCLUSIVE")
    assert q1(q1_numbers(helmet_labels=45, helmet_hi=9.9))[0] == "ADOPT ROI"


def test_q1_needs_ten_lovo_estimates_and_nan_is_not_negative():
    assert q1(q1_numbers(loco=[-1.0] * 9))[0].startswith("INCONCLUSIVE")
    assert q1(q1_numbers(loco=[-1.0] * 7 + [NAN] * 3))[0] == "ADOPT ROI"
    assert q1(q1_numbers(loco=[-1.0] * 6 + [NAN] * 4))[0].startswith("INCONCLUSIVE")


def test_q2_adopt_and_each_failure():
    good = {"all_bd": -6.0, "all_hi": -1.0, "loco": [-2.0] * 10, "max_drop": 2.0}
    assert q2(good)[0] == "ADOPT idle gate"
    for bad in ({"all_bd": -4.9}, {"all_hi": 0.0}, {"loco": [-2.0] * 6 + [3.0] * 4},
                {"max_drop": 2.01}, {"max_drop": None}):
        assert q2({**good, **bad})[0].startswith("NOT ADOPTED")
