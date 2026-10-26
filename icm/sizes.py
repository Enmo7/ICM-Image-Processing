"""Object-size bins used everywhere in the project.

COCO's "small" (area < 32^2) is kept for comparability with published numbers, and a
"tiny" bin (area < 16^2) is split out of it: on large frames (VisDrone, site cameras)
32^2 is a lenient bar, and the tiny objects are the ones compression destroys first.
Areas are box areas (w * h) in pixels of the ORIGINAL image.
"""

BIG = 1e10

# label -> (min_area, max_area), half-open [min, max)
SIZE_BINS = {
    "all": (0.0, BIG),
    "tiny": (0.0, 16.0 ** 2),
    "small": (16.0 ** 2, 32.0 ** 2),       # small, excluding tiny
    "coco_small": (0.0, 32.0 ** 2),        # COCO definition, tiny included
    "medium": (32.0 ** 2, 96.0 ** 2),
    "large": (96.0 ** 2, BIG),
}


def size_label(area):
    """Exclusive bin of one box: tiny, small, medium or large."""
    for name in ("tiny", "small", "medium", "large"):
        lo, hi = SIZE_BINS[name]
        if lo <= area < hi:
            return name
    return "large"
