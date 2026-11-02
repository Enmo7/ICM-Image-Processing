"""One table of single operating points on one split, for choosing training settings.

    python scripts/train/compare_points.py --tag yolo11m --split val --codecs A B C

A BD-rate needs a curve; a tuning run has one quality level. So settings are compared
here by their real bpp and AP at that level, on the val split. Numbers from this table
choose settings only: reported gains come from evaluate_curves.py on the test split.
"""
import argparse

from icm.runs import load_runs

METRICS = ["AP_all", "AP_tiny", "AP_small", "AP_medium", "AP_large"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/coco/gt_val500.json")
    ap.add_argument("--results", default="results/coco")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", default="val", choices=["val"])
    ap.add_argument("--codecs", nargs="+", required=True)
    a = ap.parse_args()
    runs = load_runs(a.results, a.gt, a.tag, set(a.codecs), a.split)
    print("setting".ljust(40) + "   bpp" + "".join(m[3:].rjust(8) for m in METRICS))
    for codec in a.codecs:
        for p in runs[codec]:
            m = p.evaluation.metrics()
            print(p.label.ljust(40) + f"{p.bpp.mean():6.3f}"
                  + "".join(f"{m[k]:8.3f}" for k in METRICS))


if __name__ == "__main__":
    main()
