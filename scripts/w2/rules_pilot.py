"""rules/pilot_v1.yaml (7ca6697) as pure functions of the measured numbers; tested on
made-up numbers in tests/test_pilot.py before they see real ones.

Choices the rule text leaves open, fixed here before any dev number exists:
- "small-person labels" and AP_small are the primary judge's (YOLO11m): the rule names
  YOLO11m for AP_all and gives no other judge for AP_small.
- Numbers are compared unrounded; a missing or NaN number never meets a check
  (rules_w2.ok), so a point that cannot be evaluated cannot be chosen or claimed.
- "X% fewer bytes" = (1 - pooled ratio) x 100, one decimal.
"""
from rules_w2 import ok

SMALL_MIN = 50


def ge(x, thr):
    return ok(x) and x >= thr


def lt(x, thr):
    return ok(x) and x < thr


def le(x, thr):
    return ok(x) and x <= thr


def dev_qualifies(p, n_small):
    """p: {'AP_all', 'AP_small'} of one CQ (YOLO11m, pooled dev)."""
    return ge(p["AP_all"], 0.95) and (n_small < SMALL_MIN or ge(p["AP_small"], 0.90))


def choose_on_dev(points, n_small):
    """points: {cq: {'AP_all', 'AP_small'}}. The highest qualifying CQ, or None."""
    good = [cq for cq, p in points.items() if dev_qualifies(p, n_small)]
    return max(good) if good else None


def claim_checks(n):
    """n: ratio, ratio_hi, ap_all, ap_all_lo, ap26_all, ap_small, n_small,
    per_camera_ratio {camera: ratio}. Returns [(text, met)] in the rule's order."""
    small = n["n_small"] >= SMALL_MIN
    cams = n["per_camera_ratio"]
    return [
        ("pooled bytes ratio ours/camera <= 0.80 with 95% upper bound < 1.0",
         le(n["ratio"], 0.80) and lt(n["ratio_hi"], 1.0)),
        ("persons AP_all (YOLO11m) >= 0.95 with 95% lower bound >= 0.93",
         ge(n["ap_all"], 0.95) and ge(n["ap_all_lo"], 0.93)),
        ("YOLO26m persons AP_all >= 0.93 (point estimate)", ge(n["ap26_all"], 0.93)),
        (f"if test has >= {SMALL_MIN} small-person labels ({n['n_small']}): AP_small >= "
         "0.90 (point estimate)" + ("" if small else " -> not applicable"),
         ge(n["ap_small"], 0.90) if small else True),
        ("ratio < 1.0 on every camera (point estimate)",
         len(cams) > 0 and all(lt(r, 1.0) for r in cams.values())),
    ]


def claim_on_test(n, v2=False):
    """(result text, checks). The result is the rule's sentence or 'no claim'.
    v2: rules/pilot_v2.yaml (377017e), the same five checks, its own sentence."""
    checks = claim_checks(n)
    if all(m for _, m in checks):
        x = (1 - n["ratio"]) * 100
        if v2:
            return (f"pilot-hour claim (v2): {x:.1f}% fewer bytes than the camera at "
                    "persons AP >= 0.95"), checks
        return f"pilot-hour claim: {x:.1f}% fewer bytes than the camera at AP >= 0.95", checks
    return "no claim", checks
