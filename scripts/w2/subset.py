"""BD-rate and AP table on a SUBSET of the videos (Hikvision only, public only).

    .venv/Scripts/python scripts/w2/subset.py --gt data/w2/gt_yolo11m_person.json
        --tag yolo11m_person --anchor w2_plain --test w2_roi --videos hik_sos2 ...
        --metrics AP_all --out results/w2/subset_x.json

Why: rules/video_w2.yaml asks for the Hikvision subset's persons AP_all point estimate
(q1) and for vehicle AP per arm on the public and Hikvision subsets (report only).
Same machinery as the pooled numbers (icm.runs, icm.curve, icm.bdrate PCHIP over the
shared AP range); the interval is the paired cluster bootstrap restricted to the
subset's own 10-s groups (2000 draws, seed 0), shown as context only.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from icm.bdrate import bd_rate                                  # noqa: E402
from icm.bootstrap import make_draws                            # noqa: E402
from icm.curve import curve                                     # noqa: E402
from icm.runs import image_groups, load_runs                    # noqa: E402


def subset_bd(anchor, test, metric, pos, groups, draws, seed):
    """Point BD-rate on positions `pos` and a bootstrap interval over their groups."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        point = bd_rate(*curve(anchor, metric, pos), *curve(test, metric, pos))
        sub, _ = make_draws(len(pos), np.asarray(groups)[pos], draws, seed)
        vals = np.array([bd_rate(*curve(anchor, metric, pos[d]), *curve(test, metric, pos[d]))
                         for d in sub])
    vals = vals[np.isfinite(vals)]
    ci = np.percentile(vals, [2.5, 97.5]).tolist() if len(vals) else [None, None]
    return {"bd_rate": float(point), "ci95": ci, "valid_draws": int(len(vals))}


def main():
    ap = argparse.ArgumentParser()
    for name in ("--gt", "--results", "--tag", "--anchor", "--test", "--out"):
        ap.add_argument(name, required=name != "--results", default="results/w2")
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--metrics", nargs="+", default=["AP_all"])
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    runs = load_runs(a.results, a.gt, a.tag, {a.anchor, a.test})
    groups = image_groups(a.gt)
    pos = np.flatnonzero([str(g).split("#")[0] in a.videos for g in groups])
    out = {"videos": a.videos, "frames": int(len(pos)), "points": {}, "bd_rate": {}}
    print(f"{a.tag}: {a.test} vs {a.anchor} on {len(pos)} frames of {a.videos}")
    for codec in (a.anchor, a.test):
        for p in sorted(runs[codec], key=lambda p: p.bpp[pos].mean()):
            m = p.evaluation.metrics(pos, [k.split("_", 1)[1] for k in a.metrics])
            out["points"][p.label] = {"bpp": float(p.bpp[pos].mean()),
                                      **{k: float(m[k]) for k in a.metrics}}
            print(f"  {p.label:22s} bpp {p.bpp[pos].mean():.5f}  " +
                  "  ".join(f"{k} {m[k]:.3f}" for k in a.metrics))
    for metric in a.metrics:
        r = subset_bd(runs[a.anchor], runs[a.test], metric, pos, groups, a.draws, a.seed)
        out["bd_rate"][metric] = r
        print(f"  BD-rate {metric}: {r['bd_rate']:+.1f}%  95% CI {r['ci95']}"
              f"  ({r['valid_draws']} valid draws)")
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
