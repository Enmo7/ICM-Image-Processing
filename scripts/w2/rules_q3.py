"""rules/video_w2_q3.yaml as pure functions of the measured numbers (tested on made-up
numbers in tests/test_w2_q3_rules.py before it sees real ones).

Per arm the same five checks (adopt_A_if_all); the interval is the arm's own level:
95% for A (the primary arm), 98.3% for B and C (Bonferroni over the 3 arms, 1 - 0.05/3).
The caller passes, per arm, the interval at that level. A missing or NaN number never
meets a check (rules_w2.lt), so an arm that cannot be evaluated cannot be adopted.
Choice (rule text): A passes -> A is the profile (whatever B and C do); else if B and/or
C pass -> the passing one, the lower primary-judge AP_all BD-rate if both pass; else
the default profile stays plain hevc_nvenc (q1).
"""
from rules_w2 import lt

LEVEL = {"A": "95%", "B": "98.3%", "C": "98.3%"}


def arm_checks(n, level):
    """n: all_bd, all_hi, loco (list), small_hi, other_bd, hik_bd -> [(text, met)]."""
    neg = sum(1 for v in n["loco"] if lt(v, 0))
    return [
        (f"persons AP_all BD-rate vs plain (primary judge) < -10% with {level} upper "
         "bound < 0, pooled", lt(n["all_bd"], -10) and lt(n["all_hi"], 0)),
        (f"negative in >= 7 of 10 leave-one-video-out estimates ({neg} of "
         f"{len(n['loco'])})", neg >= 7 and len(n["loco"]) == 10),
        (f"persons AP_small BD-rate (primary judge) {level} upper bound < +10%",
         lt(n["small_hi"], 10)),
        ("the other judge: persons AP_all BD-rate point estimate < 0", lt(n["other_bd"], 0)),
        ("Hikvision subset (3 videos): persons AP_all point estimate < 0",
         lt(n["hik_bd"], 0)),
    ]


def q3(nums):
    """nums: {'A': n, 'B': n, 'C': n}. Returns (decision, {arm: checks}, passed arms)."""
    checks = {k: arm_checks(nums[k], LEVEL[k]) for k in ("A", "B", "C")}
    passed = [k for k, c in checks.items() if all(m for _, m in c)]
    if "A" in passed:
        decision = "ADOPT arm A (yolo26s, imgsz 1280, conf 0.25) as the ROI profile"
    elif passed:
        best = min(passed, key=lambda k: nums[k]["all_bd"])
        decision = (f"ADOPT arm {best} as the ROI profile" + (
            " (B and C pass: lower primary-judge AP_all BD-rate)" if len(passed) > 1 else ""))
    else:
        decision = ("DROP (no arm passes): default profile stays plain hevc_nvenc (q1)")
    return decision, checks, passed
