"""Pilot: persons AP at single CQ points, with 95% cluster-bootstrap intervals.

    W2_SET=pilot PILOT_SPLIT=dev .venv/Scripts/python scripts/w2/pilot_ap.py \
        --tag yolo11m_person --cq 38 [--draws 2000]

rules/pilot_v1.yaml compares single CQ points with the camera's own frames (which score
AP 1.0 by definition: the labels ARE the judge on those frames), so there is no curve
pair and no BD-rate: just AP_all and AP_small of one point, pooled over the split's
videos, plus a percentile interval. AP = week 1/2's (icm.evaluation, pycocotools
AP@[.5:.95], maxDets 500; labels score >= 0.5, 0.25-0.5 = ignore regions); AP_small =
icm's "small" bin (16^2-32^2 px, tiny excluded), as in the week-1/2 rules.
Bootstrap: icm.bootstrap.make_draws over the images' groups (1-min within a camera,
frames.py with GROUP_S 60), 2000 draws, seed 0; both bins from the same draws.
Reads results/pilot/<split>/w2_plain/cq<Q>/dets_<tag>.json (q3_merge.py) and the labels
data/pilot/<split>/gt_<tag>.json. Writes results/pilot/<split>/ap_<tag>_cq<Q>.json:
point, interval, label counts (persons, small, tiny) and per-camera points.
One process per (tag, CQ) so the bootstraps run in parallel (CPU only).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from judges import gt_path
from pilot_bytes import camera_of
from sources import PILOT, RESULTS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from icm.bootstrap import make_draws                            # noqa: E402
from icm.evaluation import Evaluation                           # noqa: E402
from icm.runs import image_groups                               # noqa: E402
from icm.sizes import SIZE_BINS, size_label                     # noqa: E402

BINS = ["all", "small"]


def counts(gt, img_ids=None):
    """Confident (non-ignore) person labels by size bin over these images."""
    keep = None if img_ids is None else set(img_ids)
    anns = [a for a in gt["annotations"] if not a["iscrowd"]
            and (keep is None or a["image_id"] in keep)]
    out = {"persons": len(anns)}
    for b in ("tiny", "small", "medium", "large"):
        out[b] = sum(1 for a in anns if size_label(a["area"]) == b)
    return out


def main():
    if not PILOT:
        raise SystemExit("run with W2_SET=pilot PILOT_SPLIT=dev|test")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cq", type=int, required=True)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert SIZE_BINS["small"] == (256.0, 1024.0)
    gt = json.loads(gt_path(a.tag).read_text())
    dets_file = RESULTS / "w2_plain" / f"cq{a.cq}" / f"dets_{a.tag}.json"
    dets = json.loads(dets_file.read_text())
    ev = Evaluation(gt, dets)
    groups = image_groups(gt_path(a.tag))            # ev.img_ids order (sorted ids)
    draws, n_groups = make_draws(len(groups), groups, a.draws, a.seed)
    full = ev.metrics()
    vals = {b: [] for b in BINS}
    for pos in draws:
        m = ev.metrics(pos, BINS)
        for b in BINS:
            vals[b].append(m[f"AP_{b}"])
    out = {"tag": a.tag, "cq": a.cq, "dets": str(dets_file.relative_to(RESULTS.parents[1])),
           "n_images": len(ev.img_ids), "n_groups": n_groups, "draws": a.draws,
           "seed": a.seed, "labels": counts(gt)}
    for b in BINS:
        v = np.array([x for x in vals[b] if np.isfinite(x)])
        out[f"AP_{b}"] = full[f"AP_{b}"]
        out[f"AP_{b}_ci95"] = [float(x) for x in np.percentile(v, [2.5, 97.5])] \
            if len(v) else [float("nan")] * 2
        out[f"AP_{b}_valid_draws"] = int(len(v))
    video = {im["id"]: im["group"].split("#")[0] for im in gt["images"]}
    out["per_camera"] = {}
    for cam in sorted({camera_of(v + "#") for v in video.values()}):
        ids = [i for i, v in video.items() if camera_of(v + "#") == cam]
        m = Evaluation(gt, dets, img_ids=ids).metrics()
        out["per_camera"][cam] = {"AP_all": m["AP_all"], "AP_small": m["AP_small"],
                                  "labels": counts(gt, ids)}
    out_file = RESULTS / f"ap_{a.tag}_cq{a.cq}.json"
    out_file.write_text(json.dumps(out, indent=1))
    print(a.tag, f"cq{a.cq}", {k: out[k] for k in ("AP_all", "AP_all_ci95", "AP_small",
                                                     "AP_small_ci95", "labels")})


if __name__ == "__main__":
    main()
