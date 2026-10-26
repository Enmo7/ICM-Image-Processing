"""Reading AP / AR numbers out of an accumulated COCOeval.

Why not COCOeval.summarize(): it is hard-wired to the three COCO size labels and the
maxDets [1, 10, 100]. Our size bins (tiny, small, ...) and maxDets (up to 500) need the
numbers read directly from the arrays that accumulate() fills:

    eval["precision"]  shape [T, R, K, A, M]  IoU thr x recall pts x class x area x maxDets
    eval["recall"]     shape [T, K, A, M]

Entries equal to -1 mean "no ground truth of this kind" and must be excluded from means.
"""
import numpy as np


def _mean(values):
    """Mean of the valid (> -1) entries; NaN when there are none (e.g. no tiny objects)."""
    valid = values[values > -1]
    return float(np.mean(valid)) if valid.size else float("nan")


def read_metrics(ev):
    """Dict of AP, AP50, AP75 and AR for every size bin of an accumulated COCOeval."""
    precision = ev.eval["precision"]
    recall = ev.eval["recall"]
    iou = ev.params.iouThrs
    m = len(ev.params.maxDets) - 1               # use the largest maxDets setting
    at50 = np.isclose(iou, 0.50)
    at75 = np.isclose(iou, 0.75)
    out = {}
    for a, label in enumerate(ev.params.areaRngLbl):
        out[f"AP_{label}"] = _mean(precision[:, :, :, a, m])
        out[f"AP50_{label}"] = _mean(precision[at50, :, :, a, m])
        out[f"AP75_{label}"] = _mean(precision[at75, :, :, a, m])
        out[f"AR_{label}"] = _mean(recall[:, :, a, m])
    out["n_images"] = len(ev.params.imgIds)
    return out
