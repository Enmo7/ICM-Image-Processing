"""One table of single operating points on one split, for choosing training settings.

    python scripts/train/compare_points.py --tag yolo11m --split val --codecs A B C
        [--curve cheng2020_mse_val]

A BD-rate needs a curve; a tuning run has one quality level. So settings are compared
here by their real bpp and AP at that level, on the val split. With --curve, a second
block gives each point's AP minus the curve's AP at the same bpp (linear between the
curve's points, blank outside them): the gain at equal rate, which is what decides.
Numbers from this table choose settings only: reported gains come from
evaluate_curves.py on the test split.
"""
import argparse

import numpy as np

from icm.runs import load_runs

METRICS = ["AP_all", "AP_tiny", "AP_small", "AP_medium", "AP_large"]


def rows(runs, codecs):
    """[(label, bpp, metrics)] in the order the codecs were given."""
    return [(p.label, p.bpp.mean(), p.evaluation.metrics())
            for c in codecs for p in sorted(runs[c], key=lambda p: p.bpp.mean())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/coco/gt_val500.json")
    ap.add_argument("--results", default="results/coco")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", default="val", choices=["val"])
    ap.add_argument("--codecs", nargs="+", required=True)
    ap.add_argument("--curve", default=None, help="codec whose curve is the reference")
    a = ap.parse_args()
    runs = load_runs(a.results, a.gt, a.tag, set(a.codecs) | {a.curve} - {None}, a.split)
    head = "setting".ljust(40) + "   bpp" + "".join(m[3:].rjust(8) for m in METRICS)
    print(head)
    for label, bpp, m in rows(runs, a.codecs):
        print(label.ljust(40) + f"{bpp:6.3f}" + "".join(f"{m[k]:8.3f}" for k in METRICS))
    if a.curve is None:
        return
    ref = rows(runs, [a.curve])
    print(f"\nAP minus {a.curve} at the same bpp\n" + head)
    for label, bpp, m in rows(runs, a.codecs):
        cells = []
        for k in METRICS:
            xs, ys = [r[1] for r in ref], [r[2][k] for r in ref]
            inside = xs[0] <= bpp <= xs[-1]
            cells.append(f"{m[k] - np.interp(bpp, xs, ys):+8.3f}" if inside else " " * 8)
        print(label.ljust(40) + f"{bpp:6.3f}" + "".join(cells))


if __name__ == "__main__":
    main()
