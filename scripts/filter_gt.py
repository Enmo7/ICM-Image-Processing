"""Ground truth limited to the images that hold a confident object of chosen size bins.

    python scripts/filter_gt.py --gt data/real/gt_hardhat.json --bins tiny small
        --out data/real/gt_hardhat_with_tiny_small.json

Why: the ROI oracle raises QP on the background. On a frame without any target object
that saves bits and costs almost no AP, so the pooled BD-rate mixes two effects:
"protect the objects" and "spend little on empty frames". Any scene-change or
motion detector could do the second. Evaluating with this file (pass it as --gt to
scripts/evaluate_curves.py with a --label) isolates the first. Bitrate and AP are both
computed over the kept frames, so the comparison stays paired.
"""
import argparse
import json
from pathlib import Path

from icm.gt_stats import describe
from icm.sizes import size_label


def filter_split(gt, split):
    """Copy of `gt` keeping one split: a codec run on that split alone can be detected."""
    out = dict(gt)
    out["images"] = [im for im in gt["images"] if im.get("split") == split]
    keep = {im["id"] for im in out["images"]}
    out["annotations"] = [a for a in gt["annotations"] if a["image_id"] in keep]
    return out


def filter_gt(gt, bins):
    """Copy of `gt` keeping only images with a confident box in `bins`."""
    keep = {a["image_id"] for a in gt["annotations"]
            if not a.get("iscrowd", 0) and size_label(a["area"]) in bins}
    out = dict(gt)
    out["images"] = [im for im in gt["images"] if im["id"] in keep]
    out["annotations"] = [a for a in gt["annotations"] if a["image_id"] in keep]
    out["filtered_to_bins"] = list(bins)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--bins", nargs="+", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if (a.bins is None) == (a.split is None):
        raise SystemExit("give exactly one of --bins and --split")
    gt = json.loads(Path(a.gt).read_text())
    out = filter_split(gt, a.split) if a.split else filter_gt(gt, a.bins)
    Path(a.out).write_text(json.dumps(out))
    print(describe(out), "->", a.out)


if __name__ == "__main__":
    main()
