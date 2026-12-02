"""Step 4c: per-video tables (report only, not the rules): rates, AP, idle share.

    .venv/Scripts/python scripts/w2/report.py

Writes results/w2/per_video.json (per video, arm and CQ: kbit/s, bytes, persons
AP_all of both judges on that video's sampled frames; idle fraction; Hikvision native
rate) and results/w2/per_video_rates.txt (the same as a table).
Hikvision native rate: the camera's own HEVC payload over the same first 180 s
(packet sizes of the .avi, packets.py). Indicative only: the camera codes at another
quality and GOP; it is NOT a claim of the rules.
"""
import json
import sys
from pathlib import Path

import numpy as np

from judges import gt_path
from packets import packet_sizes
from sampling import kbit_s
from sources import ALIASES, ARMS, ENC, HIK, RESULTS, cut_seconds, source_path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from icm.runs import image_groups, load_runs                    # noqa: E402

TAGS = ["yolo11m_person", "yolo26m_person"]


def per_video_ap(tag):
    """{alias: {codec/setting: AP_all on that video's frames}}."""
    runs = load_runs(RESULTS, gt_path(tag), tag, set(ARMS))
    videos = np.array([str(g).split("#")[0] for g in image_groups(gt_path(tag))])
    out = {}
    for alias in ALIASES:
        pos = np.flatnonzero(videos == alias)
        out[alias] = {p.label: float(p.evaluation.metrics(pos, ["all"])["AP_all"])
                      for pts in runs.values() for p in pts}
    return out


def main():
    rates = json.loads((RESULTS / "rates.json").read_text())
    aps = {t: per_video_ap(t) for t in TAGS}
    table, lines = {}, []
    for alias in ALIASES:
        det = json.loads((ENC / alias / "job_det.json").read_text())
        # why the gate fires so rarely: detection frames where yolo26s (conf >= 0.25,
        # what the gate sees) found nobody at all
        boxes = json.loads((ENC / alias / "boxes_yolo26s.json").read_text()).values()
        v = {"idle_fraction": det["idle"]["idle_fraction"], "frames": det["source_frames"],
             "fps": det["fps"], "idle_switches": len(det["idle"]["to_active"]),
             "detections_without_person": sum(1 for b in boxes if not b),
             "detection_frames": len(boxes), "arms": {}}
        if alias in HIK:
            sizes = packet_sizes(source_path(alias), raw_hevc=False, seconds=cut_seconds(alias))
            v["native_kbit_s"] = kbit_s(sum(sizes), len(sizes), det["fps"])
            v["native_frames"] = len(sizes)
        lines.append(f"\n{alias}: {v['frames']} frames at {v['fps']} fps, idle fraction "
                     f"{v['idle_fraction']:.3f} ({v['idle_switches']} idle->active), yolo26s "
                     f"saw nobody on {v['detections_without_person']}/{v['detection_frames']}"
                     " detection frames" + (f", camera's own HEVC {v['native_kbit_s']:.1f}"
                                                    f" kbit/s ({v['native_frames']} frames)"
                                                    if alias in HIK else ""))
        lines.append(f"  {'arm/setting':18s} {'kbit/s':>9s} " +
                     " ".join(f"{t + ' AP_all':>21s}" for t in TAGS))
        for key, r in rates[alias].items():
            ap = {t: aps[t][alias].get(key) for t in TAGS}
            v["arms"][key] = {**r, **{f"AP_all_{t}": ap[t] for t in TAGS}}
            lines.append(f"  {key:18s} {r['kbit_s']:9.1f} " +
                         " ".join(f"{ap[t]:21.3f}" for t in TAGS))
        table[alias] = v
    (RESULTS / "per_video.json").write_text(json.dumps(table, indent=1))
    head = ("Per-video rates (whole clip, HEVC payload) and persons AP_all on that video's "
            "sampled frames.\nReport only: the decisions use the pooled numbers "
            "(q1_decision.txt, q2_decision.txt). Source: results/w2/rates.json, "
            "dets_*.json; scripts/w2/report.py\n")
    (RESULTS / "per_video_rates.txt").write_text(head + "\n".join(lines) + "\n")
    print(head + "\n".join(lines))


if __name__ == "__main__":
    main()
