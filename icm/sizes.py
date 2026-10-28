"""Object-size bins used everywhere in the project.

COCO's "small" (area < 32^2) is kept for comparability with published numbers, and a
"tiny" bin (area < 16^2) is split out of it: on large frames (VisDrone, site cameras)
32^2 is a lenient bar, and the tiny objects are the ones compression destroys first.
Areas are box areas (w * h) in pixels of the ORIGINAL image.

Bins are half-open [lo, hi): an object of area exactly 16^2 is small, not tiny, and
size_label() and pycocotools must agree on that. pycocotools tests the ground truth with
`area < lo or area > hi`, i.e. an INCLUSIVE [lo, hi] range (cocoeval.py, evaluateImg),
so the ranges handed to it end at hi - EPS (see coco_area_ranges). Official COCO uses
inclusive [0, 32^2] for "small": the only objects classified differently here are those
with area exactly 1024, which is why coco_small can differ from a published AP_small
by a rounding hair, never more.
"""

BIG = 1e10          # "no upper bound" (COCO itself uses 1e5 ** 2 = 1e10)
EPS = 1e-6          # turns pycocotools' inclusive upper bound into our exclusive one

# label -> (min_area, max_area), half-open [min, max)
SIZE_BINS = {
    "all": (0.0, BIG),
    "tiny": (0.0, 16.0 ** 2),
    "small": (16.0 ** 2, 32.0 ** 2),       # small, excluding tiny
    "coco_small": (0.0, 32.0 ** 2),        # COCO definition, tiny included
    "medium": (32.0 ** 2, 96.0 ** 2),
    "large": (96.0 ** 2, BIG),
}

EXCLUSIVE = ("tiny", "small", "medium", "large")   # every object falls in exactly one


def size_label(area):
    """Exclusive bin of one box: tiny, small, medium or large."""
    for name in EXCLUSIVE:
        lo, hi = SIZE_BINS[name]
        if lo <= area < hi:
            return name
    return "large"


def coco_area_ranges():
    """SIZE_BINS as pycocotools wants them: lists, and [lo, hi) encoded as [lo, hi-EPS]."""
    return [[lo, hi - EPS] for lo, hi in SIZE_BINS.values()]
