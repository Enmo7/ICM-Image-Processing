"""A quick health report of a ground-truth file: empty images, boxes per size bin.

Printed after building pseudo-labels and after subsetting COCO. Two things it catches:
- a detector that finds nothing on half of the frames (wrong weights, wrong classes,
  or frames the model cannot handle) would otherwise go unnoticed until AP comes out
  suspiciously high on an almost empty test set;
- a size-bin with 12 objects, which cannot support a BD-rate claim no matter what the
  bootstrap says.
"""
from collections import Counter

from .sizes import EXCLUSIVE, size_label


def gt_stats(gt):
    """Dict: n_images, n_empty, per-bin counts of confident boxes, n_ignore."""
    confident = [a for a in gt["annotations"] if not a.get("iscrowd", 0)]
    with_boxes = {a["image_id"] for a in confident}
    sizes = Counter(size_label(a["area"]) for a in confident)
    return {"n_images": len(gt["images"]),
            "n_empty": sum(im["id"] not in with_boxes for im in gt["images"]),
            "n_ignore": len(gt["annotations"]) - len(confident),
            **{f"n_{b}": sizes[b] for b in EXCLUSIVE}}


def describe(gt):
    """One readable line, e.g. '363 images (41 empty), 316 tiny / 38 small / ...'."""
    s = gt_stats(gt)
    bins = " / ".join(f"{s[f'n_{b}']} {b}" for b in EXCLUSIVE)
    line = f"{s['n_images']} images ({s['n_empty']} empty), {bins}, {s['n_ignore']} ignore"
    if s["n_images"] and s["n_empty"] / s["n_images"] > 0.3:
        line += "\nWARNING: more than 30% of the images hold no confident object"
    return line
