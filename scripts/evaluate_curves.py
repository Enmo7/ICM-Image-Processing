"""Rate-accuracy table and BD-rates (with bootstrap intervals) for every codec run.

    python scripts/evaluate_curves.py --gt data/real/gt_yolo11m_person.json
        --results results/real --tag yolo11m_person --anchor jpeg
        [--only x265 x265_444] [--split test] [--label roi]

Prints, per codec, one row per setting (bpp and AP per size bin), then the BD-rate of
every other codec against the anchor for each metric, with a 95% interval from the
paired cluster bootstrap and P(gain) = share of draws where the codec saves bits.
The bootstrap draws are generated ONCE (fixed seed) and shared by every codec and
metric, so all intervals come from the same resampled test sets. The "reference" row
(detector on the uncompressed images, bpp = file size) is the ceiling every codec is
measured against and never enters a BD-rate.

--only limits the study to these codecs (plus anchor and reference); on COCO a full
run costs hours, nearly all of it matching codecs the question does not need.
--split test restricts to that split of a COCO subset (required for learned codecs).
Output: results/<dataset>/summary_<tag>[_vs_<anchor>][_<split>][_<label>].json, with
provenance. Each option changes the file name, so no study overwrites another.
"""
import argparse
import json
import math
from pathlib import Path

from icm.bootstrap import bootstrap_bd_rate, make_draws
from icm.provenance import provenance
from icm.runs import image_groups, load_runs

METRICS = ["AP_all", "AP_tiny", "AP_small", "AP_coco_small", "AP_medium", "AP_large"]
REFERENCE = "reference"


def fmt(x):
    return "  n/a " if x is None or math.isnan(x) else f"{x:6.3f}"


def summary_path(a):
    """File name that states the anchor, split and label of this study."""
    name = f"summary_{a.tag}"
    name += "" if a.anchor == "jpeg" else f"_vs_{a.anchor}"
    name += f"_{a.split}" if a.split else ""
    return Path(a.results) / (name + (f"_{a.label}" if a.label else "") + ".json")


def main():
    ap = argparse.ArgumentParser()
    for name in ("--gt", "--results", "--tag"):
        ap.add_argument(name, required=True)
    ap.add_argument("--anchor", default="jpeg")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", nargs="*", default=None, help="test codecs to include")
    ap.add_argument("--split", default=None, choices=["train", "val", "test"])
    ap.add_argument("--label", default=None, help="name of this study in the file name")
    ap.add_argument("--metrics", nargs="+", default=METRICS, help="BD-rates of these only")
    a = ap.parse_args()

    wanted = None if a.only is None else {a.anchor, REFERENCE, *a.only}
    runs = load_runs(a.results, a.gt, a.tag, wanted, a.split)
    groups = image_groups(a.gt, a.split)
    draws, n_groups = make_draws(len(groups), groups, a.draws, a.seed)
    summary = {"points": {}, "bd_rate": {},
               "provenance": provenance({**vars(a), "n_groups": n_groups})}
    print("setting".ljust(22) + "   bpp " + "".join(m[3:].rjust(11) for m in METRICS))
    order = sorted(runs, key=lambda c: (c != REFERENCE, c))     # reference row first
    for codec in order:
        for p in sorted(runs[codec], key=lambda p: p.bpp.mean()):
            m = p.evaluation.metrics()
            summary["points"][p.label] = {"bpp": float(p.bpp.mean()), **m}
            print(p.label.ljust(22) + f"{p.bpp.mean():6.3f}"
                  + "".join(fmt(m[k]).rjust(11) for k in METRICS))

    for codec in order:
        if codec in (a.anchor, REFERENCE):
            continue
        for metric in a.metrics:
            anchor_acc = [summary["points"][p.label][metric] for p in runs[a.anchor]]
            if all(math.isnan(x) for x in anchor_acc):   # bin empty in the ground truth
                print(f"BD-rate {codec} on {metric}: skipped, no such objects in gt")
                continue
            r = bootstrap_bd_rate(runs[a.anchor], runs[codec], metric, groups,
                                  draws=draws)
            summary["bd_rate"][f"{codec}|{metric}"] = r
            lo, hi = r["range"]
            print(f"BD-rate {codec} vs {a.anchor} on {metric}: {r['bd_rate']:+.1f}% "
                  f"[{r['ci95'][0]:+.1f}, {r['ci95'][1]:+.1f}] 98.3% [{r['ci983'][0]:+.1f}, "
                  f"{r['ci983'][1]:+.1f}]  P(gain)={r['p_gain']:.2f}"
                  f"  over {lo:.2f}-{hi:.2f}; best {a.anchor} {r['max_anchor']:.2f},"
                  f" {codec} {r['max_test']:.2f}", flush=True)
    out = summary_path(a)
    out.write_text(json.dumps(summary, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
