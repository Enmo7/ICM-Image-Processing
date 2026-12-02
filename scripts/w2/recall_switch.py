"""q2 check: person recall in the 2 s after each idle -> active switch, idle gate vs ROI.

    .venv/Scripts/python scripts/w2/recall_switch.py [--tag yolo11m_person]

rules/video_w2.yaml q2_idle_gate: "recall of persons in the 2 s after each idle->active
switch drops <= 2 points". How it is measured (fixed before this file first ran):
- switches: the idle gate's idle -> active frames, from each video's det job log
  (edge/idle.py; every arm of a video uses the same cached boxes, so the same switches);
- window: sampled frames (1 per s) at positions switch <= n < switch + 2 s of frames;
- recall: pseudo-labels of the judge (score >= 0.5, not the ignore band) matched one-to-
  one at IoU >= 0.5 (edge/match.py) by the judge's detections on the coded frame with
  score >= 0.25 (edge/agreement.py's convention: a person whose confidence only dips
  is not lost), pooled over all windows of all videos;
- drop = recall(ROI) - recall(ROI + idle) at the SAME CQ, in points; the criterion is
  met if the drop is <= 2 points at every CQ of the grid (pooled drop: info only).
Output: results/w2/q2_recall_after_switch_<tag>.json and a printed table.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from judges import gt_path
from sampling import after_switch
from sources import ALIASES, ARMS, DATA, ENC, RESULTS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edge.match import matched                                  # noqa: E402


def xyxy(b):
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def window_ids(rows):
    """Image ids of the sampled frames inside a switch window, per video."""
    ids = {}
    for alias in ALIASES:
        log = json.loads((ENC / alias / "job_det.json").read_text())
        mine = {r["frame"]: r["id"] for r in rows if r["video"] == alias}
        win = round(2.0 * log["fps"])
        ids[alias] = [mine[f] for f in after_switch(log["idle"]["to_active"], mine, win)]
    return ids


def recall(gt_boxes, dets, ids, thr=0.25):
    """(kept, total) over the images `ids`."""
    test = defaultdict(list)
    for d in dets:
        if d["score"] >= thr:
            test[d["image_id"]].append(xyxy(d["bbox"]))
    kept = total = 0
    for i in ids:
        ref = gt_boxes.get(i, [])
        kept += int(matched(ref, test.get(i, [])).sum())
        total += len(ref)
    return kept, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="yolo11m_person")
    a = ap.parse_args()
    rows = json.loads((DATA / "manifest.json").read_text())
    gt = json.loads(gt_path(a.tag).read_text())
    gt_boxes = defaultdict(list)
    for g in gt["annotations"]:
        if not g["iscrowd"]:
            gt_boxes[g["image_id"]].append(xyxy(g["bbox"]))
    wins = window_ids(rows)
    ids = [i for v in wins.values() for i in v]
    out = {"tag": a.tag, "frames_in_windows": {k: len(v) for k, v in wins.items()},
           "labels_in_windows": int(sum(len(gt_boxes.get(i, [])) for i in ids)), "cq": {}}
    for cq in ARMS["w2_roi_idle"][1]:
        res = {}
        for codec in ("w2_roi", "w2_roi_idle"):
            dets = json.loads((RESULTS / codec / f"cq{cq}" / f"dets_{a.tag}.json").read_text())
            k, t = recall(gt_boxes, dets, ids)
            res[codec] = {"kept": k, "total": t, "recall": k / t if t else None}
        r0, r1 = res["w2_roi"]["recall"], res["w2_roi_idle"]["recall"]
        res["drop_points"] = None if r0 is None else 100 * (r0 - r1)
        out["cq"][f"cq{cq}"] = res
        print(f"cq{cq}: ROI {res['w2_roi']['kept']}/{res['w2_roi']['total']}  idle "
              f"{res['w2_roi_idle']['kept']}/{res['w2_roi_idle']['total']}  drop "
              f"{res['drop_points'] if res['drop_points'] is None else round(res['drop_points'], 2)}")
    drops = [v["drop_points"] for v in out["cq"].values()]
    out["max_drop_points"] = None if None in drops else float(np.max(drops))
    k = [sum(v[c]["kept"] for v in out["cq"].values()) for c in ("w2_roi", "w2_roi_idle")]
    t = sum(v["w2_roi"]["total"] for v in out["cq"].values())
    out["pooled_drop_points"] = 100 * (k[0] - k[1]) / t if t else None
    print("windows:", out["frames_in_windows"], "labels:", out["labels_in_windows"])
    (RESULTS / f"q2_recall_after_switch_{a.tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
