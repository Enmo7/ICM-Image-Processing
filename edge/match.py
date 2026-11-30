"""Did a person seen on the original frame survive coding? Matched recall at IoU 0.5.

Pure numpy (tested in tests/test_edge_logic.py). Used by agreement.py: the judge detector
runs on the original frame (reference) and on the decoded frame (test); a reference
person counts as kept if one test box overlaps it with IoU >= 0.5. Each test box can
match one reference box only (greedy by IoU, largest first), so one big blob on the
decoded frame cannot "explain" a whole group of people.

This is a deliberately simple check, not AP: its job is to show that bytes are not
saved by erasing people. Size bins follow COCO areas on the native frame.
"""
import numpy as np

BINS = {"small": (0, 32 ** 2), "medium": (32 ** 2, 96 ** 2), "large": (96 ** 2, 1e18)}


def iou_matrix(a, b):
    """IoU of every box of a (N, 4) against every box of b (M, 4), xyxy -> (N, M)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def matched(ref, test, thr=0.5):
    """Boolean per reference box: has a one-to-one partner in test with IoU >= thr."""
    ref = np.asarray(ref, float).reshape(-1, 4)
    out = np.zeros(len(ref), bool)
    if len(ref) == 0 or len(test) == 0:
        return out
    m = iou_matrix(ref, test)
    used = np.zeros(m.shape[1], bool)
    for flat in np.argsort(-m, axis=None):          # greedy, best pairs first
        i, j = np.unravel_index(flat, m.shape)
        if m[i, j] < thr:
            break
        if not out[i] and not used[j]:
            out[i], used[j] = True, True
    return out


def size_bin(box):
    """'small' / 'medium' / 'large' by COCO area of an xyxy box."""
    area = (box[2] - box[0]) * (box[3] - box[1])
    return next(k for k, (lo, hi) in BINS.items() if lo <= area < hi)


def recall_by_bin(pairs, thr=0.5):
    """{bin: (kept, total)} plus 'all', over (ref_boxes, test_boxes) frame pairs."""
    counts = {k: [0, 0] for k in (*BINS, "all")}
    for ref, test in pairs:
        for box, ok in zip(np.asarray(ref, float).reshape(-1, 4), matched(ref, test, thr)):
            for k in (size_bin(box), "all"):
                counts[k][0] += int(ok)
                counts[k][1] += 1
    return {k: tuple(v) for k, v in counts.items()}
