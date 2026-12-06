"""Pilot v2 claim (rules/pilot_v2.yaml, 377017e) -> results/pilot2/claim.txt, every
number copied from a named file.

    .venv/Scripts/python scripts/w2/pilot2_decide.py

The setting is FIXED by the rule (plain hevc_nvenc, CQ 40, 10-s GOP; no choice is made
on this hour), so there is no dev step: all six 10-min segments (_00.._05) of the new
recording are test. The five checks are rules_pilot.claim_checks verbatim (the v2 rule
repeats v1's claim block); only the sentence differs (claim_on_test(v2=True)).
CQ 38 and 42 are encoded and judged too, report only (pilot_report.py v2).
"""
import json
from pathlib import Path

from rules_pilot import claim_on_test

R = Path(__file__).resolve().parents[2] / "results" / "pilot2"
RULE, CQ = "rules/pilot_v2.yaml (377017e)", 40


def load(name):
    return json.loads((R / "test" / name).read_text()), f"test/{name}"


def ci(v):
    return f"[{v[0]:.4f}, {v[1]:.4f}]"


def main():
    a, fa = load(f"ap_yolo11m_person_cq{CQ}.json")
    b, fb = load(f"ap_yolo26m_person_cq{CQ}.json")
    r, fr = load(f"ratio_cq{CQ}.json")
    n = {"ratio": r["pooled_ratio"], "ratio_hi": r["ci95"][1], "ap_all": a["AP_all"],
         "ap_all_lo": a["AP_all_ci95"][0], "ap26_all": b["AP_all"],
         "ap_small": a["AP_small"], "n_small": a["labels"]["small"],
         "per_camera_ratio": r["per_camera_ratio"]}
    result, checks = claim_on_test(n, v2=True)
    cams = "  ".join(f"{k} {v:.4f}" for k, v in n["per_camera_ratio"].items())
    body = [
        f"claim (v2), {RULE}; numbers copied from the files named next to them.",
        f"  setting fixed in the rule: plain hevc_nvenc CQ {CQ}, 10-s GOP; test = all six "
        f"segments _00.._05 of the new recording (60 min, {len(r['videos'])} videos), "
        "opened once; 1-min groups, 2000 draws, seed 0", "",
        f"  pooled bytes ratio ours/camera   {n['ratio']:.4f} {ci(r['ci95'])}  ({fr})",
        f"  per-camera ratio                 {cams}  ({fr})",
        f"  persons AP_all (YOLO11m)         {a['AP_all']:.4f} {ci(a['AP_all_ci95'])}  ({fa})",
        f"  persons AP_all (YOLO26m)         {b['AP_all']:.4f} {ci(b['AP_all_ci95'])}  ({fb})",
        f"  persons AP_small (YOLO11m)       {a['AP_small']:.4f} {ci(a['AP_small_ci95'])}  ({fa})",
        f"  labels (YOLO11m, test)           {a['labels']['persons']} persons, "
        f"{a['labels']['small']} small, {a['labels']['tiny']} tiny  ({fa})", "",
        "  claim (all must hold):"]
    body += [f"    {t:<88} -> {'met' if m else 'NOT met'}" for t, m in checks]
    body += ["", f"  RESULT: {result}"]
    if result != "no claim":
        body += ["  limits: one hour of one site (4 cameras); daytime only; "
                 + ("no small persons in view (0 small-person labels), no small-object "
                    "statement" if n["n_small"] < 50 else f"{n['n_small']} small-person labels")
                 + "; 'equal accuracy' = AP against the camera's own frames"]
    (R / "claim.txt").write_text("\n".join(body + [""]))
    print("\n".join(body))


if __name__ == "__main__":
    main()
