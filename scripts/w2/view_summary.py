"""Step 5c (viewing): summary.txt per video and a playback check of every file.

    .venv/Scripts/python scripts/w2/view_summary.py [--only pub_bkk11 ...]

Needs view_make.py's files and the judges' detections on the plain file
(judge.py --view). Persons kept = pseudo-labels of the judge on the source (score >=
0.5) matched one-to-one at IoU >= 0.5 by its detections (score >= 0.25) on the coded
frame, over the sampled frames (1 per s): the edge/agreement.py convention. The
playback check decodes each file completely (errors are listed) and counts its frames
and container duration. Not a measurement for the rules.
"""
import argparse
import json
import re
import subprocess
from collections import defaultdict

from judges import dets_dir, gt_path
from packets import packet_sizes
from recall_switch import recall, xyxy
from sources import ALIASES, DATA, RESULTS
from view_make import FFMPEG, OUT

FILES = ["source.mp4", "plain_matched.mp4", "roi_cq38.mp4", "side_by_side.mp4"]


def playback(path):
    """(frames, container seconds, decode errors) of one file."""
    r = subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-i", str(path), "-map",
                        "0:v:0", "-f", "null", "-"], capture_output=True, text=True)
    info = subprocess.run([FFMPEG, "-hide_banner", "-i", str(path)], capture_output=True,
                          text=True).stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info)
    dur = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else None
    return len(packet_sizes(path, raw_hevc=False)), dur, r.stderr.strip()[:300]


def kept(tag, ids, dets):
    gt = defaultdict(list)
    for g in json.loads(gt_path(tag).read_text())["annotations"]:
        if not g["iscrowd"] and g["image_id"] in ids:
            gt[g["image_id"]].append(xyxy(g["bbox"]))
    return recall(gt, [d for d in dets if d["image_id"] in ids and d["category_id"] == 1], ids)


def one(alias, rows):
    spec = json.loads((DATA / "view" / f"{alias}.json").read_text())
    ids = {r["id"] for r in rows if r["video"] == alias}
    plain = json.loads((dets_dir("view_plain", "matched") / f"{alias}.json").read_text())
    folder, lines = OUT / alias, [f"{alias}: what is in this folder (see ../README.txt)", ""]
    lines.append(f"  {'file':20s} {'bytes':>11s} {'kbit/s':>8s} {'frames':>7s} {'seconds':>8s}")
    rates = {"source.mp4": spec["source_kbit_s"], "plain_matched.mp4": spec["plain_kbit_s"],
             "roi_cq38.mp4": spec["roi_kbit_s"]}
    for f in FILES:
        n, dur, err = playback(folder / f)
        rate = f"{rates[f]:8.1f}" if f in rates else "       -"
        lines.append(f"  {f:20s} {(folder / f).stat().st_size:11d} {rate} {n:7d} "
                     f"{dur if dur is None else round(dur, 2)!s:>8s}" + (f"  ERRORS: {err}" if err else ""))
    lines += ["", "  kbit/s = HEVC payload of the coded stream over the clip (the source: its "
              "own stream);", f"  plain target tries: " + "; ".join(
                  f"{t['target_kbit_s']:.1f} -> {t['achieved_kbit_s']:.1f}" for t in spec["tries"])
              + f" (final {100 * spec['off_by']:+.1f} % vs ROI)", "",
              f"  persons kept on {len(ids)} sampled frames (1 per s), IoU 0.5:"]
    for tag, judge in (("yolo11m_person", "yolo11m"), ("yolo26m_person", "yolo26m")):
        roi = json.loads((RESULTS / "w2_roi" / "cq38" / f"dets_{tag}.json").read_text())
        (kp, tp), (kr, tr) = kept(tag, ids, plain[judge]), kept(tag, ids, roi)
        lines.append(f"    {judge}: plain {kp} / {tp}   ROI {kr} / {tr}")
    (folder / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    rows = json.loads((DATA / "manifest.json").read_text())
    for alias in a.only or ALIASES:
        one(alias, rows)


if __name__ == "__main__":
    main()
