"""q3 step 4b: apply rules/video_w2_q3.yaml VERBATIM to the measured numbers.

    .venv/Scripts/python scripts/w2/decide_q3.py

Reads only files written by run_eval_q3.sh, each named next to its number:
results/w2/q3_parts/summary_<tag>_vs_w2_plain_q3<arm>_<metric>.json (BD-rate, 95% and
98.3% intervals), q3_loco_<tag>_<arm>.txt, q3_subset_hik_<tag>_<arm>.json. Writes
results/w2/q3_decision.txt like q1_decision.txt. Logic: rules_q3.py (tested). """
import json
import re

from decide import fmt, loco
from q3_arms import OTHER, PRIMARY, Q3
from rules_q3 import LEVEL, q3
from sources import RESULTS

HEAD = "rules/video_w2_q3.yaml (72a32e3); numbers copied from the files named next to them."
NAME = {"yolo11m_person": "YOLO11m", "yolo26m_person": "YOLO26m"}


def bd(tag, arm, metric):
    """(point, ci95, ci983, AP range, file) of one BD-rate part."""
    name = f"q3_parts/summary_{tag}_vs_w2_plain_q3{arm}_{metric}.json"
    r = json.loads((RESULTS / name).read_text())["bd_rate"][f"w2_q3{arm}|{metric}"]
    return r["bd_rate"], r["ci95"], r["ci983"], r["range"], name


def iv(c):                                          # one interval, as text
    return f"[{fmt(c[0])}, {fmt(c[1])}]"

def line(name, b, level):
    """One BD-rate row: the 95% interval always, the 98.3% one for B and C."""
    ivs = f"95% {iv(b[1])}" + (f"  98.3% {iv(b[2])}" if level != "95%" else "")
    return f"    {name:30s} {fmt(b[0])}  {ivs}  over AP {b[3][0]:.2f}-{b[3][1]:.2f}  ({b[4]})"


def holdout():
    """Report-only lines: arm A vs plain on the 3 live recordings (point estimates)."""
    out = ["  report only, NOT a gate: holdout (3 live camera recordings, 10 min each, arm A vs "
           "plain, same method, point estimates; cam102 has no person labels: read each alone)"]
    for tag in NAME:
        name = f"holdout/summary_{tag}_vs_w2_plain_q3holdout.json"
        if not (RESULTS / name).is_file():
            return out + [f"    {name}: not computed"]
        bd = json.loads((RESULTS / name).read_text())["bd_rate"]
        out += [f"    persons {m} ({NAME[tag]}) {fmt(bd[f'w2_q3A|{m}']['bd_rate'])}  ({name})"
                for m in ("AP_all", "AP_small") if f"w2_q3A|{m}" in bd]
        lv = f"holdout/q3_holdout_loco_{tag}.txt"     # rows: cam102, cam402, cam502
        alone = re.findall(r"alone:\s+([+-]?(?:\d+\.\d+|nan))%", (RESULTS / lv).read_text())
        # review: cam102 has no labels (its frames move the pooled rate, add no true AP)
        out += [f"      without cam102/402/502: " + " ".join(fmt(v) for v in loco(lv))
                + f"; each alone: " + " ".join(fmt(float(v)) for v in alone) + f"  ({lv})"]
    gt = json.loads((RESULTS / "holdout/labels/gt_yolo11m_person.json").read_text())
    cams = {m["id"]: m["video"] for m in
            json.loads((RESULTS / "holdout/labels/manifest.json").read_text())}
    n = {c: sum(1 for a in gt["annotations"] if not a["iscrowd"] and cams[a["image_id"]] == c)
         for c in sorted(set(cams.values()))}
    return out + ["    YOLO11m person labels per camera: " + ", ".join(
        f"{c} {k}" for c, k in n.items()) + "  (holdout/labels/gt_yolo11m_person.json)", ""]


def main():
    nums, rows = {}, []
    for codec, (w, imgsz, conf, _) in Q3.items():
        arm, pri, oth = codec[-1], PRIMARY[codec], OTHER[codec]
        lev = LEVEL[arm]
        a, sm, ot = bd(pri, arm, "AP_all"), bd(pri, arm, "AP_small"), bd(oth, arm, "AP_all")
        lfile = f"q3_loco_{pri}_{arm}.txt"
        lv = loco(lfile)
        hfile = f"q3_subset_hik_{pri}_{arm}.json"
        hik = json.loads((RESULTS / hfile).read_text())["bd_rate"]["AP_all"]["bd_rate"]
        ci = 1 if lev == "95%" else 2
        nums[arm] = {"all_bd": a[0], "all_hi": a[ci][1], "loco": lv, "small_hi": sm[ci][1],
                     "other_bd": ot[0], "hik_bd": hik}
        rows += [f"  arm {arm} = {codec}: {w.stem}, imgsz {imgsz}, conf {conf:g}; primary judge "
                 f"{NAME[pri]}, intervals {lev}",
                 line(f"persons AP_all ({NAME[pri]})", a, lev),
                 line(f"persons AP_small ({NAME[pri]})", sm, lev),
                 line(f"persons AP_all ({NAME[oth]}, other)", ot, lev),
                 f"    {'LOVO persons AP_all (' + NAME[pri] + ')':30s} "
                 + " ".join(fmt(v) for v in lv) + f"  ({lfile})",
                 f"    {'Hikvision subset AP_all':30s} {fmt(hik)}  ({hfile})", ""]
    decision, checks, passed = q3(nums)
    out = [f"q3_roi_1280_vs_plain, {HEAD}",
           "  anchor w2_plain (q1's files, hevc_nvenc CQ 26-50), tests w2_q3A/B/C (ROI, encoder",
           "  detector at imgsz 1280, CQ 26-42), 10 videos, paired cluster bootstrap 2000 draws,",
           "  seed 0, 10-s groups; rate = per-frame GOP mean; 98.3% = 1 - 0.05/3 (Bonferroni)",
           "  helmets (q1 rule): 24 helmet labels < 30, not applied (q1_decision.txt)", ""]
    out += rows
    for arm, part in checks.items():
        out += [f"  adopt_{arm}_if_all ({LEVEL[arm]} intervals):"]
        out += [f"    {t:92s} -> {'met' if m else 'NOT met'}" for t, m in part]
    out += ["", f"  arms passing every check: {', '.join(passed) or 'none'}",
            f"  DECISION: {decision}", ""] + holdout()
    (RESULTS / "q3_decision.txt").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
