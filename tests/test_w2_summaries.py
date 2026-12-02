"""scripts/w2/summaries.parse_curves: an evaluate_curves.py printout -> numbers (made up)."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "w2"))
from summaries import parse_curves                              # noqa: E402

TEXT = """setting                  bpp         all       tiny      small coco_small     medium      large
w2_plain/cq50          0.005      0.680       n/a       0.228      0.228      0.390      0.790
w2_roi/cq42            0.011      0.775       n/a       0.139      0.139      0.450      0.909
BD-rate w2_roi vs w2_plain on AP_all: +147.2% [+127.4, +161.3]  P(gain)=0.00  over 0.78-0.85; best w2_plain 0.97, w2_roi 0.85
BD-rate w2_roi on AP_tiny: skipped, no such objects in gt
BD-rate w2_roi vs w2_plain on AP_small: +nan% [+506.4, +1166.5]  P(gain)=0.00  over 0.21-0.09; best x
"""


def test_points_table_is_read_with_na_as_nan():
    p = parse_curves(TEXT)["points"]
    assert set(p) == {"w2_plain/cq50", "w2_roi/cq42"}
    assert p["w2_roi/cq42"]["bpp"] == 0.011 and p["w2_roi/cq42"]["AP_all"] == 0.775
    assert math.isnan(p["w2_plain/cq50"]["AP_tiny"]) and p["w2_plain/cq50"]["AP_large"] == 0.79


def test_bd_lines_give_point_interval_and_range():
    bd = parse_curves(TEXT)["bd_rate"]
    r = bd["w2_roi|AP_all"]
    assert r["bd_rate"] == 147.2 and r["ci95"] == [127.4, 161.3] and r["p_gain"] == 0.0
    assert r["range"] == [0.78, 0.85]
    assert "w2_roi|AP_tiny" not in bd                     # skipped metric: no entry
    assert math.isnan(bd["w2_roi|AP_small"]["bd_rate"])     # NaN point, finite interval
    assert bd["w2_roi|AP_small"]["ci95"] == [506.4, 1166.5]


def test_bonferroni_interval_is_read_when_printed():
    line = ("BD-rate w2_q3B vs w2_plain on AP_all: -12.0% [-20.5, -3.1] 98.3% [-23.0, +0.4]"
            "  P(gain)=0.99  over 0.80-0.95; best w2_plain 0.97, w2_q3B 0.96")
    r = parse_curves(line)["bd_rate"]["w2_q3B|AP_all"]
    assert r["bd_rate"] == -12.0 and r["ci95"] == [-20.5, -3.1]
    assert r["ci983"] == [-23.0, 0.4] and r["range"] == [0.8, 0.95]
    assert "ci983" not in parse_curves(TEXT)["bd_rate"]["w2_roi|AP_all"]   # old printout
