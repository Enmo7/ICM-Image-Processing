"""scripts/w2/rules_q3.py: rules/video_w2_q3.yaml on made-up numbers."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "w2"))
from rules_q3 import LEVEL, arm_checks, q3                      # noqa: E402

GOOD = {"all_bd": -20.0, "all_hi": -5.0, "loco": [-20.0] * 10, "small_hi": 5.0,
        "other_bd": -8.0, "hik_bd": -3.0}


def arm(**kw):
    return {**GOOD, **kw}


def test_levels_are_bonferroni_for_the_secondary_arms():
    assert LEVEL == {"A": "95%", "B": "98.3%", "C": "98.3%"}
    assert "98.3% upper bound" in arm_checks(GOOD, "98.3%")[0][0]


def test_each_check_can_fail_alone():
    bad = [dict(all_bd=-9.9), dict(all_hi=0.0), dict(loco=[-1.0] * 6 + [1.0] * 4),
           dict(loco=[-1.0] * 9), dict(small_hi=10.0), dict(other_bd=0.0),
           dict(hik_bd=0.5), dict(hik_bd=math.nan)]
    for kw in bad:
        assert not all(m for _, m in arm_checks(arm(**kw), "95%")), kw
    assert all(m for _, m in arm_checks(GOOD, "95%"))


def test_seven_of_ten_lovo_is_enough():
    assert arm_checks(arm(loco=[-1.0] * 7 + [2.0] * 3), "95%")[1][1]


def test_a_wins_whenever_it_passes():
    d, _, passed = q3({"A": arm(all_bd=-11.0), "B": arm(all_bd=-40.0), "C": GOOD})
    assert passed == ["A", "B", "C"] and d.startswith("ADOPT arm A")


def test_only_secondary_arms_pass_lower_bd_wins():
    d, _, passed = q3({"A": arm(hik_bd=1.0), "B": arm(all_bd=-15.0), "C": arm(all_bd=-25.0)})
    assert passed == ["B", "C"] and d.startswith("ADOPT arm C")
    d, _, _ = q3({"A": arm(hik_bd=1.0), "B": arm(all_bd=-15.0), "C": arm(small_hi=20.0)})
    assert d.startswith("ADOPT arm B") and "lower" not in d


def test_none_pass_drops_to_plain():
    d, checks, passed = q3({k: arm(all_bd=147.0, all_hi=160.0) for k in "ABC"})
    assert passed == [] and d.startswith("DROP") and set(checks) == {"A", "B", "C"}
