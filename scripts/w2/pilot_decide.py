"""Pilot decision files (rules/pilot_v1.yaml), every number copied from a named file.

    .venv/Scripts/python scripts/w2/pilot_decide.py choose   # dev -> results/pilot/choice.txt
    .venv/Scripts/python scripts/w2/pilot_decide.py claim    # test -> results/pilot/claim.txt

choose: choose_on_dev over the dev grid (YOLO11m AP_all / AP_small per CQ, pilot_ap.py),
  with the YOLO26m points and the bytes ratios beside them (report only, not inputs);
  also writes choice.json (the chosen CQ, read by `claim`). Run BEFORE any test encode.
claim: claim_on_test verbatim at the chosen CQ (rules_pilot.py), test files only.
No environment variables needed: the split folders are named here.
"""
import json
import sys
import time
from pathlib import Path

from rules_pilot import SMALL_MIN, choose_on_dev, claim_on_test

R = Path(__file__).resolve().parents[2] / "results" / "pilot"
RULE = "rules/pilot_v1.yaml (7ca6697)"


def load(split, name):
    return json.loads((R / split / name).read_text()), f"{split}/{name}"


def ci(v):
    return f"[{v[0]:.4f}, {v[1]:.4f}]"


def choose():
    cqs = sorted(int(p.stem.split("cq")[1]) for p in (R / "dev").glob("ap_yolo11m_person_cq*.json"))
    lines, points = [], {}
    for cq in cqs:
        a, fa = load("dev", f"ap_yolo11m_person_cq{cq}.json")
        b, fb = load("dev", f"ap_yolo26m_person_cq{cq}.json")
        r, fr = load("dev", f"ratio_cq{cq}.json")
        points[cq] = {"AP_all": a["AP_all"], "AP_small": a["AP_small"]}
        lines.append(f"  CQ {cq}: YOLO11m AP_all {a['AP_all']:.4f} {ci(a['AP_all_ci95'])}"
                     f"  AP_small {a['AP_small']:.4f} {ci(a['AP_small_ci95'])}  ({fa})\n"
                     f"         YOLO26m AP_all {b['AP_all']:.4f}  ({fb})  [report only]\n"
                     f"         bytes ratio ours/camera {r['pooled_ratio']:.4f} "
                     f"{ci(r['ci95'])}  ({fr})  [report only]")
    labels = a["labels"]
    chosen = choose_on_dev(points, labels["small"])
    head = (f"choose_on_dev, {RULE}; written {time.strftime('%Y-%m-%d %H:%M')} BEFORE any "
            "test-segment encode or judge run.\n  dev = segments _00 _01 (minutes 0-20) of "
            "main101/201/401/501, 8 videos; plain hevc_nvenc 10-s GOP (edge.offline);\n"
            "  judges imgsz 1280, 1 frame/s, labels = judge on the camera's frames, conf >= "
            "0.5; intervals: cluster bootstrap, 1-min groups, 2000 draws, seed 0\n"
            f"  YOLO11m dev labels: {labels['persons']} persons, {labels['small']} small "
            f"(16-32 px), {labels['tiny']} tiny  ({fa}) -> small criterion "
            f"{'applies' if labels['small'] >= SMALL_MIN else 'does not apply'} "
            f"(>= {SMALL_MIN})\n")
    rule = ("  rule: the highest CQ whose pooled persons AP_all (YOLO11m) >= 0.95 and, if dev "
            "has >= 50 small-person labels, AP_small >= 0.90\n")
    verdict = (f"  CHOICE: CQ {chosen}" if chosen is not None
               else "  CHOICE: no CQ qualifies -> no claim")
    (R / "choice.txt").write_text(head + "\n" + "\n".join(lines) + "\n\n" + rule + verdict + "\n")
    (R / "choice.json").write_text(json.dumps({"cq": chosen, "points": points,
                                               "n_small": labels["small"]}, indent=1))
    print((R / "choice.txt").read_text())


def claim():
    cq = json.loads((R / "choice.json").read_text())["cq"]
    if cq is None:
        raise SystemExit("choice.json: no CQ chosen -> no claim, nothing to test")
    a, fa = load("test", f"ap_yolo11m_person_cq{cq}.json")
    b, fb = load("test", f"ap_yolo26m_person_cq{cq}.json")
    r, fr = load("test", f"ratio_cq{cq}.json")
    n = {"ratio": r["pooled_ratio"], "ratio_hi": r["ci95"][1], "ap_all": a["AP_all"],
         "ap_all_lo": a["AP_all_ci95"][0], "ap26_all": b["AP_all"],
         "ap_small": a["AP_small"], "n_small": a["labels"]["small"],
         "per_camera_ratio": r["per_camera_ratio"]}
    result, checks = claim_on_test(n)
    cams = "  ".join(f"{k} {v:.4f}" for k, v in n["per_camera_ratio"].items())
    body = [
        f"claim_on_test, {RULE}; numbers copied from the files named next to them.",
        f"  chosen CQ {cq} (choice.txt); test = segments _04 _05 (minutes 40-60), 8 videos,"
        " opened once after choice.txt; plain hevc_nvenc 10-s GOP; 1-min groups, 2000"
        " draws, seed 0", "",
        f"  pooled bytes ratio ours/camera   {n['ratio']:.4f} {ci(r['ci95'])}  ({fr})",
        f"  per-camera ratio                 {cams}  ({fr})",
        f"  persons AP_all (YOLO11m)         {a['AP_all']:.4f} {ci(a['AP_all_ci95'])}  ({fa})",
        f"  persons AP_all (YOLO26m)         {b['AP_all']:.4f} {ci(b['AP_all_ci95'])}  ({fb})",
        f"  persons AP_small (YOLO11m)       {a['AP_small']:.4f} {ci(a['AP_small_ci95'])}  ({fa})",
        f"  labels (YOLO11m, test)           {a['labels']['persons']} persons, "
        f"{a['labels']['small']} small, {a['labels']['tiny']} tiny  ({fa})", "",
        "  claim_on_test (all must hold):"]
    body += [f"    {t:<88} -> {'met' if m else 'NOT met'}" for t, m in checks]
    body += ["", f"  RESULT: {result}", ""]
    (R / "claim.txt").write_text("\n".join(body))
    print("\n".join(body))


if __name__ == "__main__":
    {"choose": choose, "claim": claim}[sys.argv[1]]()
