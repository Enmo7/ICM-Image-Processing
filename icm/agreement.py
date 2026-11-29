"""How well the detector on a decoded image agrees with the detector on the original.

The encoder of a machine codec holds the original image and the frozen detector, so it
can check, before sending, whether the detector will still see what it sees on the
original. No ground truth is used: the reference is the detector's own output on the
uncompressed image. This is the signal of the detector-checked quality choice
(scripts/adaptive/).

Two scores, both in [0, 1], both 1.0 when there is nothing to agree on:
- f1(ref, dec):        F1 of greedy one-to-one matching, same class, IoU >= iou,
                       over all confident boxes (score >= conf) of both sides.
- small_recall(...):   share of the confident reference boxes smaller than 32x32
                       pixels (COCO "small" and below) found again in the decoded image.
The "small" criterion of the selection is min(f1, small_recall): the whole image must
agree AND the small objects must survive, which is what this project is about.
"""
import numpy as np

SMALL_AREA = 32 * 32


def confident(dets, conf):
    """[(class, x, y, w, h)] of the detections with score >= conf, best first."""
    keep = sorted((d for d in dets if d["score"] >= conf), key=lambda d: -d["score"])
    return [(d["category_id"], *d["bbox"]) for d in keep]


def iou(a, b):
    """IoU of two (x, y, w, h) boxes."""
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def match(ref, dec, thr):
    """Boolean per reference box: matched one-to-one by a decoded box of its class.

    Greedy in reference order (best score first), each decoded box used once:
    the same rule as COCO matching, applied between two detector outputs.
    """
    used = np.zeros(len(dec), bool)
    found = np.zeros(len(ref), bool)
    for i, (c, *rb) in enumerate(ref):
        best, best_j = thr, -1
        for j, (dc, *db) in enumerate(dec):
            if used[j] or dc != c:
                continue
            v = iou(rb, db)
            if v >= best:
                best, best_j = v, j
        if best_j >= 0:
            used[best_j], found[i] = True, True
    return found


def f1(ref_dets, dec_dets, conf=0.25, thr=0.5):
    """F1 between the confident boxes of the original and of the decoded image."""
    ref, dec = confident(ref_dets, conf), confident(dec_dets, conf)
    if not ref and not dec:
        return 1.0
    tp = int(match(ref, dec, thr).sum())
    return 2 * tp / (len(ref) + len(dec))


def small_recall(ref_dets, dec_dets, conf=0.25, thr=0.5):
    """Share of the confident small reference boxes found again (1.0 if there are none)."""
    ref, dec = confident(ref_dets, conf), confident(dec_dets, conf)
    small = [r[3] * r[4] < SMALL_AREA for r in ref]
    if not any(small):
        return 1.0
    found = match(ref, dec, thr)
    return float(found[np.array(small)].mean())


def score(ref_dets, dec_dets, criterion, conf=0.25, thr=0.5):
    """Agreement under one criterion: "all" (F1) or "small" (min of F1, small recall)."""
    s = f1(ref_dets, dec_dets, conf, thr)
    if criterion == "small":
        s = min(s, small_recall(ref_dets, dec_dets, conf, thr))
    elif criterion != "all":
        raise ValueError(f"unknown criterion {criterion!r}")
    return s
