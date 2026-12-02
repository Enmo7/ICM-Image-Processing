"""Is the ROI loss an artifact? Where do the judge's persons sit w.r.t. the keep map?

    .venv/Scripts/python scripts/w2/keep_cover.py --tag yolo11m_person [--cq 26]

For every confident pseudo-label person (judge on the SOURCE frame, score >= 0.5),
rebuild the keep map the encoder used on that frame (edge/boxes.keep_map on the cached
yolo26s boxes of the newest detection frame <= it, as edge/offline.py) and ask:
  covered   - mean keep value over the person's box >= 0.5 (box mostly kept sharp)
  enc_hit   - the encoder detector (yolo26s, imgsz 640, conf 0.25) found it: IoU >= 0.5
  roi_hit / plain_hit - the judge finds it on the decoded ROI / plain frame at the same
              CQ (IoU >= 0.5 with a detection of score >= 0.5)
Per size bin and video -> results/w2/keep_cover_<tag>.json. Diagnosis only, written
after q1's curves were seen: it enters no rule.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
from edge.boxes import keep_map                      # noqa: E402
from icm.sizes import size_label                     # noqa: E402
from sources import DATA, ENC, RESULTS               # noqa: E402


def iou(a, b):
    """IoU of two (x1, y1, x2, y2) boxes."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / u if u > 0 else 0.0


def hit(box, others):
    return any(iou(box, o) >= 0.5 for o in others)       # one IoU >= 0.5 is enough


def mean_keep(grid, box, cell=8):
    """Mean keep value over the cells the box covers (the GPU upsamples this grid)."""
    c1, r1 = int(box[0] // cell), int(box[1] // cell)
    c2, r2 = max(c1 + 1, int(-(-box[2] // cell))), max(r1 + 1, int(-(-box[3] // cell)))
    return float(grid[r1:r2, c1:c2].mean())


def judge_boxes(codec, cq, tag):
    """image id -> judge boxes (xyxy, score >= 0.5) on one arm's decoded frames."""
    out = defaultdict(list)
    for d in json.loads((RESULTS / codec / f"cq{cq}" / f"dets_{tag}.json").read_text()):
        if d["score"] >= 0.5:
            x, y, w, h = d["bbox"]
            out[d["image_id"]].append((x, y, x + w, y + h))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="yolo11m_person")
    ap.add_argument("--cq", type=int, default=26)
    a = ap.parse_args()
    gt = json.loads((DATA / f"gt_{a.tag}.json").read_text())
    man = {m["id"]: m for m in json.loads((DATA / "manifest.json").read_text())}
    roi, plain = judge_boxes("w2_roi", a.cq, a.tag), judge_boxes("w2_plain", a.cq, a.tag)
    cache, stats = {}, defaultdict(lambda: defaultdict(int))
    for ann in (g for g in gt["annotations"] if not g["iscrowd"]):   # no ignore band
        m, i = man[ann["image_id"]], ann["image_id"]
        if (v := m["video"]) not in cache:
            dets = json.loads((ENC / v / "boxes_yolo26s.json").read_text())
            cache[v] = (np.array(sorted(map(int, dets))), dets)
        keys, dets = cache[v]          # newest detection frame <= this frame: its boxes
        enc = [b[:4] for b in dets[str(keys[np.searchsorted(keys, m["frame"], "right") - 1])]]
        x, y, w, h = ann["bbox"]
        box = (x, y, x + w, y + h)
        cov = mean_keep(keep_map(enc, m["width"], m["height"]), box) >= 0.5
        r = hit(box, roi[i])
        row = {"n": 1, "covered": cov, "enc_hit": hit(box, enc), "roi_hit": r,
               "plain_hit": hit(box, plain[i]), "roi_hit_covered": r and cov,
               "roi_hit_uncovered": r and not cov}
        for key in ("all", size_label(w * h), v):
            for f, val in row.items():
                stats[key][f] += int(val)
    out = {"tag": a.tag, "cq": a.cq, "encoder": "yolo26s imgsz 640 conf 0.25 every N",
           "groups": {k: dict(s) for k, s in stats.items()}}
    (RESULTS / f"keep_cover_{a.tag}.json").write_text(json.dumps(out, indent=1))
    print(f"{a.tag}, CQ {a.cq}: per group, share of judge persons (score >= 0.5 on source)")
    print(f"{'group':16}{'n':>6}{'covered':>9}{'enc_rec':>9}{'roi_rec':>9}{'plain_rec':>10}"
          f"{'roi|cov':>9}{'roi|uncov':>10}")
    for k, s in stats.items():
        n, c = s["n"], s["covered"]
        f = [c / n, s["enc_hit"] / n, s["roi_hit"] / n, s["plain_hit"] / n,
             s["roi_hit_covered"] / c if c else float("nan"),
             s["roi_hit_uncovered"] / (n - c) if n > c else float("nan")]
        print(f"{k:16}{n:6d}" + "".join(f"{x:9.3f}" for x in f))


if __name__ == "__main__":
    main()
