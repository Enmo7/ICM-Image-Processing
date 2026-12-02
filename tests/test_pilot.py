"""scripts/w2/pilot_bytes.py and rules_pilot.py (rules/pilot_v1.yaml) on made-up numbers."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "w2"))
from pilot_bytes import (camera_of, group_labels, group_sums, key_gaps,  # noqa: E402
                         parse_packets, per_camera, pooled_ratio)
from rules_pilot import choose_on_dev, claim_checks, claim_on_test  # noqa: E402

CRC = """#tb 0: 1/25
#stream#, dts, pts, duration, size, hash
0, 0, 0, 1, 300, 0x1
0, 1, 1, 1, 20, 0x2, F=0x0
0, 2, 2, 1, 30, 0x3, F=0x0
0, 3, 3, 1, 310, 0x4
1, 3, 3, 1, 99, 0x5
0, 4, 4, 1, 25, 0x6, F=0x5
"""


def test_framecrc_sizes_and_key_flags():
    assert parse_packets(CRC) == [(300, True), (20, False), (30, False), (310, True),
                                  (25, True)]
    assert key_gaps([True, False, False, True, False, True]) == [3, 2]


def test_groups_are_minutes_within_a_video():
    labels = group_labels("cam101_04", 3001, 25.0)
    assert labels[0] == labels[1499] == "cam101_04#0"
    assert labels[1500] == "cam101_04#1" and labels[3000] == "cam101_04#2"
    assert camera_of("cam101_04#2") == "cam101"
    assert group_sums([1, 2, 3], ["a#0", "a#0", "a#1"]) == {"a#0": 3, "a#1": 3}
    with pytest.raises(ValueError):
        group_sums([1, 2], ["a#0"])


def test_pooled_ratio_is_ratio_of_sums_and_draws_resample_groups():
    ours = {"cam1_00#0": 10, "cam1_00#1": 30, "cam2_00#0": 20}
    cam = {"cam1_00#0": 100, "cam1_00#1": 100, "cam2_00#0": 100}
    point, ci = pooled_ratio(ours, cam)
    assert point == pytest.approx(60 / 300) and all(math.isnan(x) for x in ci)
    # sorted groups: cam1_00#0, cam1_00#1, cam2_00#0
    _, ci = pooled_ratio(ours, cam, [[0, 0, 0], [1, 1, 1]])
    assert ci[0] == pytest.approx(0.1 + 0.025 * 0.2) and ci[1] == pytest.approx(0.3 - 0.025 * 0.2)
    assert per_camera(ours, cam) == {"cam1": pytest.approx(0.2), "cam2": pytest.approx(0.2)}
    with pytest.raises(ValueError):
        pooled_ratio({"x#0": 1}, {"y#0": 1})


def test_choose_on_dev_takes_the_highest_qualifying_cq():
    pts = {30: {"AP_all": 0.99, "AP_small": 0.97}, 36: {"AP_all": 0.96, "AP_small": 0.91},
           40: {"AP_all": 0.951, "AP_small": 0.85}, 44: {"AP_all": 0.90, "AP_small": 0.5}}
    assert choose_on_dev(pts, n_small=50) == 36           # small bin applies
    assert choose_on_dev(pts, n_small=49) == 40           # small bin does not
    assert choose_on_dev({30: {"AP_all": 0.9499, "AP_small": 1.0}}, 0) is None
    assert choose_on_dev({30: {"AP_all": math.nan, "AP_small": 1.0}}, 0) is None
    assert choose_on_dev({30: {"AP_all": 0.95, "AP_small": math.nan}}, 60) is None


GOOD = {"ratio": 0.5, "ratio_hi": 0.6, "ap_all": 0.96, "ap_all_lo": 0.94,
        "ap26_all": 0.94, "ap_small": 0.92, "n_small": 80,
        "per_camera_ratio": {"cam101": 0.4, "cam201": 0.9}}


def test_claim_holds_and_states_the_saving():
    text, checks = claim_on_test(GOOD)
    assert text == "pilot-hour claim: 50.0% fewer bytes than the camera at AP >= 0.95"
    assert len(checks) == 5 and all(m for _, m in checks)


def test_each_claim_check_can_fail_alone():
    bad = [dict(ratio=0.81), dict(ratio_hi=1.0), dict(ap_all=0.949), dict(ap_all_lo=0.929),
           dict(ap26_all=0.9299), dict(ap_small=0.89),
           dict(per_camera_ratio={"cam101": 0.4, "cam201": 1.0}), dict(per_camera_ratio={}),
           dict(ratio=math.nan), dict(ap_all_lo=math.nan)]
    for kw in bad:
        text, checks = claim_on_test({**GOOD, **kw})
        assert text == "no claim", kw
        assert sum(not m for _, m in checks) == 1, kw


def test_small_check_only_with_50_small_labels():
    checks = claim_checks({**GOOD, "n_small": 49, "ap_small": 0.1})
    assert all(m for _, m in checks) and "not applicable" in checks[3][0]
    assert not claim_checks({**GOOD, "n_small": 50, "ap_small": 0.1})[3][1]
