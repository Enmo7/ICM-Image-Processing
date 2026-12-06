"""Pilot report_only (rules/pilot_v1.yaml), every number copied from a named file.

    .venv/Scripts/python scripts/w2/pilot_report.py      # -> results/pilot/report.txt
    .venv/Scripts/python scripts/w2/pilot_report.py v2   # -> results/pilot2/report.txt

Per split that has results (dev, test): the camera's native keyframe interval and
bitrate per camera (camera_rates.json, pilot_camera.py); the whole curve = every coded
CQ with our rate, pooled ratio and both judges' AP (ratio_cq<Q>.json, ap_<tag>_cq<Q>.json);
per-camera ratio and AP at every CQ; person / small-person label counts per camera.
The camera's own frames are the reference (AP 1.0 by definition, ratio 1.0).
"""
import json
import sys
from pathlib import Path

V2 = sys.argv[1:] == ["v2"]       # rules/pilot_v2.yaml: one split, all 60 min are test
R = Path(__file__).resolve().parents[2] / "results" / ("pilot2" if V2 else "pilot")
RULE = "rules/pilot_v2.yaml (377017e)" if V2 else "rules/pilot_v1.yaml (7ca6697)"
TAGS = ["yolo11m_person", "yolo26m_person"]


def native(split):
    """Per camera: keyframe interval (frames) and kbit/s over the split's videos."""
    v = json.loads((R / split / "camera_rates.json").read_text())["videos"]
    out = [f"  native stream per camera ({split}/camera_rates.json):"]
    for cam in sorted({a.rsplit("_", 1)[0] for a in v}):
        vs = [x for a, x in v.items() if a.startswith(cam + "_")]
        b, s = sum(x["bytes"] for x in vs), sum(x["frames"] / x["fps"] for x in vs)
        ki = [x["key_interval_frames"] for x in vs]
        out.append(f"    {cam}: {b * 8 / s / 1000:8.1f} kbit/s over {s:.1f} s; keyframe "
                   f"every {'/'.join(str(k['median']) for k in ki)} frames (median per "
                   f"segment; min {min(k['min'] for k in ki)}, max {max(k['max'] for k in ki)})"
                   f" at {vs[0]['fps']:g} fps")
    return out


def curve(split):
    cqs = sorted(int(p.stem.split("cq")[1]) for p in (R / split).glob("ratio_cq*.json"))
    out = [f"  curve, pooled ({split}/ratio_cq<Q>.json, {split}/ap_<tag>_cq<Q>.json):",
           "    CQ   ratio [95%]                 YOLO11m AP_all [95%]      AP_small [95%]"
           "            YOLO26m AP_all [95%]"]
    per = []
    for cq in cqs:
        r = json.loads((R / split / f"ratio_cq{cq}.json").read_text())
        a = {t: json.loads((R / split / f"ap_{t}_cq{cq}.json").read_text()) for t in TAGS
             if (R / split / f"ap_{t}_cq{cq}.json").is_file()}
        if len(a) < 2:
            continue
        y, z = a["yolo11m_person"], a["yolo26m_person"]
        f = "{:.4f} [{:.4f}, {:.4f}]".format
        out.append(f"    {cq:<4d} {f(r['pooled_ratio'], *r['ci95'])}  "
                   f"{f(y['AP_all'], *y['AP_all_ci95'])}  {f(y['AP_small'], *y['AP_small_ci95'])}"
                   f"  {f(z['AP_all'], *z['AP_all_ci95'])}")
        per.append(f"    CQ {cq}: " + "; ".join(
            f"{c} ratio {r['per_camera_ratio'][c]:.3f} ({r['kbit_s_ours'][c]:.0f} vs "
            f"{r['kbit_s_camera'][c]:.0f} kbit/s), AP_all {y['per_camera'][c]['AP_all']:.3f}"
            f"/{z['per_camera'][c]['AP_all']:.3f}, AP_small {y['per_camera'][c]['AP_small']:.3f}"
            for c in sorted(r["per_camera_ratio"])))
    labels = [f"  labels per camera (YOLO11m / YOLO26m, conf >= 0.5; persons, small 16-32 px,"
              f" tiny < 16 px; {split}/ap_<tag>_cq{cq}.json):"]
    for c in sorted(y["per_camera"]):
        labels.append(f"    {c}: " + " / ".join(
            "{persons} persons, {small} small, {tiny} tiny".format(**a[t]["per_camera"][c]["labels"])
            for t in TAGS))
    return out + ["  per camera (ratio ours/camera; AP_all YOLO11m/YOLO26m; AP_small YOLO11m):"] \
        + per + labels


def main():
    lines = [f"Pilot report_only, {RULE}; numbers copied from the "
             f"files named (results/{R.name}/...).",
             "  ours = plain hevc_nvenc 10-s GOP (edge.offline), bytes = HEVC elementary "
             "stream on both sides over the same frames; intervals: 1-min groups, 2000 "
             "draws, seed 0", ""]
    for split in ("dev", "test"):
        if (R / split / "camera_rates.json").is_file():
            lines += [f"{split}:"] + native(split) + curve(split) + [""]
    (R / "report.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
