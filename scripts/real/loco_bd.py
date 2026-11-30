"""Leave-one-clip-out BD-rates: does a pooled saving survive dropping any single clip?

    python scripts/real/loco_bd.py --gt data/real/gt_yolo11m_person.json
        --results results/real --tag yolo11m_person --anchor A --test T [--metrics AP_all]

Why: the pooled BD-rate over the 7 site clips can be carried by one clip (Rig_wide_view
holds 168 of the 363 sampled frames). rules/video_v2.yaml (change1_long_gop) asks for
the saving to stay negative in >= 5 of the 7 estimates made without one clip each.
Each estimate is the ordinary BD-rate (icm.bdrate, PCHIP over the shared AP range) on
the frames of the other six clips; nothing is resampled. The single-clip BD-rate is
printed too, as context only: one clip alone is often too few objects for a curve.

Clip of a frame = the part of its bootstrap group before '#' (extract_frames.py writes
"<video>#<10-s segment>"), the same key scripts/per_video.py uses.
"""
import argparse
import warnings

import numpy as np

from icm.bdrate import bd_rate
from icm.curve import curve
from icm.runs import image_groups, load_runs


def clips_of(groups):
    """{clip name: np.array of image positions} from the per-image group ids."""
    names = np.array([str(g).split("#")[0] for g in groups])
    return {c: np.flatnonzero(names == c) for c in sorted(set(names))}


def bd_on(anchor, test, metric, positions):
    """BD-rate of test vs anchor on these image positions; NaN if the curves miss."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bd_rate(*curve(anchor, metric, positions), *curve(test, metric, positions))


def main():
    ap = argparse.ArgumentParser()
    for name in ("--gt", "--results", "--tag", "--anchor", "--test"):
        ap.add_argument(name, required=True)
    ap.add_argument("--metrics", nargs="+", default=["AP_all"])
    a = ap.parse_args()
    runs = load_runs(a.results, a.gt, a.tag, {a.anchor, a.test})
    clips = clips_of(image_groups(a.gt))
    n = sum(len(p) for p in clips.values())
    print(f"{a.test} vs {a.anchor}, tag {a.tag}, {len(clips)} clips, {n} frames")
    for metric in a.metrics:
        if np.isnan(curve(runs[a.anchor], metric)[1]).all():    # bin empty in the gt
            print(f"{metric}: skipped, no such objects in gt")
            continue
        pooled = bd_on(runs[a.anchor], runs[a.test], metric, np.arange(n))
        print(f"{metric}: pooled {pooled:+.1f}%")
        loco = []
        for clip, pos in clips.items():
            rest = np.setdiff1d(np.arange(n), pos)
            out = bd_on(runs[a.anchor], runs[a.test], metric, rest)
            alone = bd_on(runs[a.anchor], runs[a.test], metric, pos)
            loco.append(out)
            print(f"  without {clip:18s} ({len(pos):3d} frames): {out:+6.1f}%   "
                  f"this clip alone: {alone:+6.1f}%")
        neg = sum(1 for v in loco if np.isfinite(v) and v < 0)
        print(f"  {metric}: negative in {neg} of {len(loco)} leave-one-clip-out estimates")


if __name__ == "__main__":
    main()
