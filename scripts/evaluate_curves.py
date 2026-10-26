"""Rate-accuracy table and BD-rates (with bootstrap intervals) for every codec run.

    python scripts/evaluate_curves.py --gt data/real/gt_yolo11m_person.json
        --results results/real --tag yolo11m_person --anchor jpeg

Prints, per codec, one row per setting (bpp and AP per size bin), then the BD-rate of
every other codec against the anchor for each metric, with a 95% interval from the
paired cluster bootstrap and P(gain) = share of draws where the codec saves bits.
Everything is also written to results/<dataset>/summary_<tag>.json.
"""
import argparse
import json
import math
from pathlib import Path

from icm.bootstrap import bootstrap_bd_rate
from icm.runs import image_groups, load_runs

METRICS = ["AP_all", "AP_tiny", "AP_small", "AP_coco_small", "AP_medium", "AP_large"]


def fmt(x):
    return "  n/a " if x is None or math.isnan(x) else f"{x:6.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--anchor", default="jpeg")
    ap.add_argument("--draws", type=int, default=200)
    a = ap.parse_args()

    runs = load_runs(a.results, a.gt, a.tag)
    groups = image_groups(a.gt)
    summary = {"points": {}, "bd_rate": {}}
    print("setting".ljust(22) + "   bpp " + "".join(m[3:].rjust(11) for m in METRICS))
    for codec, points in sorted(runs.items()):
        for p in sorted(points, key=lambda p: p.bpp.mean()):
            m = p.evaluation.metrics()
            summary["points"][p.label] = {"bpp": float(p.bpp.mean()), **m}
            print(p.label.ljust(22) + f"{p.bpp.mean():6.3f}"
                  + "".join(fmt(m[k]).rjust(11) for k in METRICS))

    for codec, points in sorted(runs.items()):
        if codec == a.anchor:
            continue
        for metric in METRICS:
            anchor_acc = [summary["points"][p.label][metric] for p in runs[a.anchor]]
            if all(math.isnan(x) for x in anchor_acc):   # bin empty in the ground truth
                print(f"BD-rate {codec} on {metric}: skipped, no such objects in gt")
                continue
            r = bootstrap_bd_rate(runs[a.anchor], points, metric, groups, a.draws)
            summary["bd_rate"][f"{codec}|{metric}"] = r
            lo, hi = r["range"]
            print(f"BD-rate {codec} vs {a.anchor} on {metric}: {r['bd_rate']:+.1f}% "
                  f"[{r['ci95'][0]:+.1f}, {r['ci95'][1]:+.1f}]  P(gain)={r['p_gain']:.2f}"
                  f"  over {lo:.2f}-{hi:.2f}; best {a.anchor} {r['max_anchor']:.2f},"
                  f" {codec} {r['max_test']:.2f}")
    out = Path(a.results) / f"summary_{a.tag}.json"
    out.write_text(json.dumps(summary, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
