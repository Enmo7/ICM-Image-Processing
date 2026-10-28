"""The one place that maps a detector's class index to a COCO category id, and back.

Two schemes exist, and mixing them up gives AP = 0 silently (every detection lands in a
category the ground truth does not have), so the scheme is stored in the ground-truth
JSON ("category_scheme") and read from there by every script:

- "index1":  category_id = class_index + 1. Used for custom detectors (e.g. the helmet
             model) and for pseudo-labels, whose categories are written by us.
- "coco91":  Ultralytics COCO-pretrained models output 80 class indices, but the COCO
             annotation files number categories 1..90 with gaps (no 12, 26, 29, ...).
             Human COCO labels use those ids, so detections must be mapped through the
             standard 80 -> 91 table below.
"""

# Ultralytics class index 0..79 -> COCO 2017 category id (the 80 ids actually used).
COCO80_TO_COCO91 = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
    25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49,
    50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74,
    75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
]

SCHEMES = ("index1", "coco91")


def category_id(class_index, scheme="index1"):
    """COCO category id of a detector class index under the given scheme."""
    if scheme == "index1":
        return int(class_index) + 1
    if scheme == "coco91":
        return COCO80_TO_COCO91[int(class_index)]
    raise ValueError(f"unknown category scheme {scheme!r}; use one of {SCHEMES}")


def class_index(cat_id, scheme="index1"):
    """Inverse of category_id()."""
    if scheme == "index1":
        return int(cat_id) - 1
    if scheme == "coco91":
        return COCO80_TO_COCO91.index(int(cat_id))
    raise ValueError(f"unknown category scheme {scheme!r}; use one of {SCHEMES}")


def scheme_of(gt):
    """Scheme recorded in a ground-truth dict; "index1" when the file predates the field."""
    return gt.get("category_scheme", "index1")
