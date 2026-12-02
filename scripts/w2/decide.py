"""Step 4b: apply rules/video_w2.yaml q1 and q2 VERBATIM to the measured numbers.

    .venv/Scripts/python scripts/w2/decide.py

Reads only files written by scripts/w2/run_eval.sh (named next to every number; a
curves study's JSON, or its printout until the JSON exists) and writes q1_decision.txt
and q2_decision.txt like results/real/long_gop_decision.txt. Logic: rules_w2.py (tested).
"""
import json
import re

from judges import gt_path
from rules_w2 import q1, q2
from summaries import load
from sources import RESULTS

HEAD = "rules/video_w2.yaml (7b75cd3); numbers copied from the files named next to them."

def bd(file, key):
    """(point, lo, hi, AP range, file read) of one BD-rate (summaries.load)."""
    s = load(file)
    r = s["bd_rate"][key]
    return r["bd_rate"], r["ci95"][0], r["ci95"][1], r.get("range"), s["_file"]


def loco(file, metric="AP_all"):
    """Leave-one-video-out estimates of `metric` from a loco_bd.py printout."""
    text = (RESULTS / file).read_text()
    block = text.split(f"{metric}: pooled", 1)[1].split("negative in", 1)[0]
    return [float(v) for v in re.findall(r"\):\s+([+-]?(?:\d+\.\d+|nan))%", block)]


def fmt(v, unit="%", nd=1):
    return "n/a" if v is None or v != v else f"{v:+.{nd}f}{unit}"


def line(name, b):
    span = f" over AP {b[3][0]:.2f}-{b[3][1]:.2f}" if b[3] else ""
    return f"  {name:34s} {fmt(b[0])} [{fmt(b[1])}, {fmt(b[2])}]{span}  ({b[4]})"


def write(path, head, rows, checks, decision):
    out = head + rows + [""]
    for title, part in checks:
        out += [f"  {title}"] + [f"    {t:88s} -> {'met' if m else 'NOT met'}" for t, m in part]
    out += ["", f"  DECISION: {decision}", ""]
    (RESULTS / path).write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


def main():
    s11, s26 = (f"summary_{j}_person_vs_w2_plain_q1.json" for j in ("yolo11m", "yolo26m"))
    a, sm, y26 = bd(s11, "w2_roi|AP_all"), bd(s11, "w2_roi|AP_small"), bd(s26, "w2_roi|AP_all")
    lv = loco("q1_loco_yolo11m_person.txt")
    hik = json.loads((RESULTS / "q1_subset_hik_yolo11m_person.json").read_text())
    hik_bd = hik["bd_rate"]["AP_all"]["bd_rate"]
    hats = sum(1 for g in json.loads(gt_path("hardhat").read_text())["annotations"]
               if not g["iscrowd"])
    hat = bd("summary_hardhat_vs_w2_plain_q1.json", "w2_roi|AP_all") if hats >= 30 \
        else (None, None, None, None, "-")
    nums = {"all_bd": a[0], "all_lo": a[1], "all_hi": a[2], "loco": lv,
            "small_lo": sm[1], "small_hi": sm[2], "y26_bd": y26[0], "hik_bd": hik_bd,
            "helmet_labels": hats, "helmet_hi": hat[2]}
    decision, adopt, drop = q1(nums)
    head = [f"q1_roi_vs_plain, {HEAD}", "  anchor w2_plain (hevc_nvenc CQ 26-50), test "
            "w2_roi (smoothing outside persons, CQ 26-42), 10 videos, paired cluster",
            "  bootstrap 2000 draws, seed 0, 10-s groups; rate = per-frame GOP mean", ""]
    rows = [line("persons AP_all (YOLO11m)", a), line("persons AP_small (YOLO11m)", sm),
            line("persons AP_all (YOLO26m)", y26),
            f"  {'LOVO persons AP_all (YOLO11m)':34s} " + " ".join(fmt(v) for v in lv)
            + "  (q1_loco_yolo11m_person.txt)",
            f"  {'Hikvision subset AP_all (YOLO11m)':34s} {fmt(hik_bd)}  "
            "(q1_subset_hik_yolo11m_person.json)",
            f"  {'helmet labels (Hikvision, >= 0.5)':34s} {hats}" + ("" if hats >= 30 else
            " (< 30: helmet criterion not applied)") + "  (data/w2/gt_hardhat.json)"]
    rows += [line("helmets AP_all (hardhat)", hat)] if hats >= 30 else []
    rows += ["", "  diagnosis written after these curves, not a rule input: q1_diagnosis.txt"]
    write("q1_decision.txt", head, rows, [("adopt_if_all:", adopt),
                                          ("drop_roi_if_any:", drop)], decision)
    s2 = "summary_yolo11m_person_vs_w2_roi_q2.json"
    b2, lv2 = bd(s2, "w2_roi_idle|AP_all"), loco("q2_loco_yolo11m_person.txt")
    rec = json.loads((RESULTS / "q2_recall_after_switch_yolo11m_person.json").read_text())
    decision2, checks2 = q2({"all_bd": b2[0], "all_hi": b2[2], "loco": lv2,
                             "max_drop": rec["max_drop_points"]})
    drops = ", ".join(f"{k} {fmt(v['drop_points'], '', 2)}" for k, v in rec["cq"].items())
    write("q2_decision.txt", [f"q2_idle_gate, {HEAD}", "  anchor w2_roi, test w2_roi_idle"
                              " (x16 after >= 2 s without a person), CQ 26-42, same frames", ""],
        [line("persons AP_all (YOLO11m)", b2),
         f"  {'LOVO persons AP_all (YOLO11m)':34s} " + " ".join(fmt(v) for v in lv2)
         + "  (q2_loco_yolo11m_person.txt)",
         f"  recall drop after idle->active (points, ROI - idle): {drops}",
         f"    {rec['labels_in_windows']} labels in {sum(rec['frames_in_windows'].values())}"
         f" frames; pooled over the CQs {fmt(rec.get('pooled_drop_points'), '', 2)} (info only,"
         " the criterion is per CQ) (q2_recall_after_switch_yolo11m_person.json)"],
        [("adopt_if_all:", checks2)], decision2)


if __name__ == "__main__":
    main()
