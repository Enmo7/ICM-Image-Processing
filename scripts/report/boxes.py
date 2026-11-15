"""Box helpers for the report figures: which ground-truth boxes are small, and which of
them the detector found. Kept apart from the drawing so they can be tested alone."""
from icm.sizes import size_label


def small_boxes(annotations):
    """Ground-truth boxes in the tiny or small bin (box area, original pixels), no crowds."""
    return [g for g in annotations if not g.get("iscrowd", 0)
            and size_label(g["bbox"][2] * g["bbox"][3]) in ("tiny", "small")]


def iou(a, b):
    """Intersection over union of two [x, y, w, h] boxes."""
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def found(gts, dets, score, thr=0.5):
    """[bool] per ground-truth box: a detection of the same class, score >= `score`,
    overlaps it with IoU >= thr. Greedy by score, each detection used once, as in COCO
    matching at one IoU threshold (a readout for a figure, not an AP)."""
    hit = [False] * len(gts)
    for d in sorted(dets, key=lambda d: -d["score"]):
        if d["score"] < score:
            break
        best, best_iou = None, thr
        for k, g in enumerate(gts):
            if not hit[k] and g["category_id"] == d["category_id"]:
                v = iou(g["bbox"], d["bbox"])
                if v >= best_iou:
                    best, best_iou = k, v
        if best is not None:
            hit[best] = True
    return hit
