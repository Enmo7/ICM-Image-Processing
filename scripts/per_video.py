"""Accuracy per video and size bin, for every codec setting.

    python scripts/per_video.py --gt data/real/gt_T.json --results results/real --tag T
        [--metric AP_small] [--min-objects 20]

Why: the pooled numbers can be driven by one clip (on the person labels, 176 of the 207
small boxes come from Rig_wide_view). A finding only counts as general if it shows up
in several videos. Cells with fewer than --min-objects ground-truth boxes of that size
are printed as "-": an AP over a handful of boxes is noise, not evidence.

Each setting is matched once over all frames; a video's number is then read from the
cached per-image matches (icm.resample), exactly as a bootstrap draw is.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from icm.evaluation import Evaluation
from icm.sizes import size_label


def videos_of(gt):
    """{video name: [image ids]} using the 'group' field written by extract_frames."""
    out = defaultdict(list)
    for im in gt["images"]:
        out[im["group"].split("#")[0]].append(im["id"])
    return dict(out)


def counts(gt, ids, bin_label):
    """Number of confident ground-truth boxes of one size bin in these images."""
    ids = set(ids)
    c = Counter(size_label(a["area"]) for a in gt["annotations"]
                if a["image_id"] in ids and not a["iscrowd"])
    return sum(c.values()) if bin_label == "all" else c[bin_label]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--metric", default="AP_small")
    ap.add_argument("--min-objects", type=int, default=20)
    a = ap.parse_args()
    gt = json.loads(Path(a.gt).read_text())
    vids = videos_of(gt)
    bin_label = a.metric.split("_", 1)[1]
    shown = [v for v, ids in vids.items() if counts(gt, ids, bin_label) >= a.min_objects]
    print(f"{a.metric}; videos with >= {a.min_objects} boxes: "
          + ", ".join(f"{v}({counts(gt, vids[v], bin_label)})" for v in shown))

    print("setting".ljust(18) + "".join(v[:16].rjust(18) for v in shown))
    for dets_file in sorted(Path(a.results).glob(f"*/*/dets_{a.tag}.json")):
        label = f"{dets_file.parent.parent.name}/{dets_file.parent.name}"
        ev = Evaluation(gt, json.loads(dets_file.read_text()))      # matched once
        row = label.ljust(18)
        for v in shown:
            positions = [ev.img_ids.index(i) for i in vids[v]]
            m = ev.metrics(positions, [bin_label])
            row += f"{m[a.metric]:18.3f}"
        print(row)


if __name__ == "__main__":
    main()
