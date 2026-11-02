"""Is one frozen detector really better than another? AP difference with a 95% interval.

    python scripts/coco/detector_difference.py --gt data/coco/gt_val500.json
        --a results/coco/reference/none/dets_yolo11m.json
        --b results/coco/reference/none/dets_yolo26m.json

Paired: both detectors are scored on the same drawn images in every draw, so image
difficulty cancels out (same reasoning as icm/bootstrap.py). The result is b minus a.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from icm.bootstrap import make_draws
from icm.evaluation import Evaluation

BINS = ["all", "tiny", "small", "coco_small", "medium", "large"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--a", required=True, help="detections of the first detector")
    ap.add_argument("--b", required=True, help="detections of the second detector")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    a = Evaluation(args.gt, json.loads(Path(args.a).read_text()))
    b = Evaluation(args.gt, json.loads(Path(args.b).read_text()))
    full_a, full_b = a.metrics(), b.metrics()
    draws, _ = make_draws(len(a.img_ids), n_draws=args.draws, seed=args.seed)

    diffs = {k: [] for k in BINS}
    for pos in draws:
        ma, mb = a.metrics(pos, BINS), b.metrics(pos, BINS)
        for k in BINS:
            diffs[k].append(mb["AP_" + k] - ma["AP_" + k])

    print("| Bin | a | b | b - a | 95% CI | P(b better) |")
    print("| --- | --- | --- | --- | --- | --- |")
    for k in BINS:
        d = np.array(diffs[k])
        lo, hi = np.percentile(d, [2.5, 97.5])
        pa, pb = full_a["AP_" + k], full_b["AP_" + k]
        print(f"| {k} | {pa:.3f} | {pb:.3f} | {pb - pa:+.3f} | [{lo:+.3f}, {hi:+.3f}] | "
              f"{np.mean(d > 0):.2f} |")


if __name__ == "__main__":
    main()
