"""rules/video_w2.yaml q1 and q2, as pure functions of the measured numbers.

Pure Python (tests/test_w2_rules.py), so the decision logic is tested on made-up
numbers before it ever sees real ones. Each check returns (text, met) and the text
quotes the threshold of the YAML verbatim; decide.py fills in the measured values.
A missing or NaN number never meets a criterion and never triggers a drop: a rule
that cannot be evaluated cannot adopt anything.
"""
import math


def ok(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def lt(x, thr):
    return ok(x) and x < thr


def gt(x, thr):
    return ok(x) and x > thr


def q1(n):
    """n: all_bd, all_hi, all_lo, loco (list), small_hi, small_lo, y26_bd, hik_bd,
    helmet_labels, helmet_hi. Returns (decision, adopt checks, drop checks)."""
    neg = sum(1 for v in n["loco"] if lt(v, 0))
    adopt = [
        ("persons AP_all BD-rate (YOLO11m) < -10% with 95% upper bound < 0, pooled",
         lt(n["all_bd"], -10) and lt(n["all_hi"], 0)),
        (f"negative in >= 7 of 10 LOVO estimates ({neg} of {len(n['loco'])})",
         neg >= 7 and len(n["loco"]) == 10),
        ("persons AP_small BD-rate (YOLO11m) 95% upper bound < +10%",
         lt(n["small_hi"], 10)),
        ("YOLO26m persons AP_all BD-rate point estimate < 0", lt(n["y26_bd"], 0)),
        ("Hikvision subset (3 videos) persons AP_all point estimate < 0", lt(n["hik_bd"], 0)),
    ]
    if ok(n["helmet_labels"]) and n["helmet_labels"] >= 30:
        adopt.append(("helmets (>= 30 boxes): AP_all BD-rate 95% upper bound < +10%",
                      lt(n["helmet_hi"], 10)))
    drop = [("persons AP_all BD-rate 95% lower bound > 0", gt(n["all_lo"], 0)),
            ("persons AP_small BD-rate 95% lower bound > +10%", gt(n["small_lo"], 10))]
    if any(m for _, m in drop):
        decision = "DROP ROI"
    elif all(m for _, m in adopt):
        decision = "ADOPT ROI"
    else:
        decision = ("INCONCLUSIVE -> default profile = plain hevc_nvenc (simpler, no "
                    "detector dependence); ROI stays an option")
    return decision, adopt, drop


def q2(n):
    """n: all_bd, all_hi, loco (list), max_drop (points). Returns (decision, checks)."""
    neg = sum(1 for v in n["loco"] if lt(v, 0))
    checks = [
        ("persons AP_all BD-rate < -5% with 95% upper bound < 0",
         lt(n["all_bd"], -5) and lt(n["all_hi"], 0)),
        (f"negative in >= 7 of 10 LOVO estimates ({neg} of {len(n['loco'])})",
         neg >= 7 and len(n["loco"]) == 10),
        ("recall of persons in the 2 s after each idle->active switch drops <= 2 points",
         ok(n["max_drop"]) and n["max_drop"] <= 2),
    ]
    decision = "ADOPT idle gate" if all(m for _, m in checks) else \
        "NOT ADOPTED (adopt_if_all not met): ROI without the idle gate"
    return decision, checks
