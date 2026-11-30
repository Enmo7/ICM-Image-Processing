"""Which pixels to keep sharp: person boxes, grown by a margin, plus a head band.

Pure numpy, no GPU, so it is unit-tested with synthetic boxes (tests/test_edge_boxes.py).

keep map: a float map in [0, 1] at a coarse grid (one cell = `cell` pixels). 1 means
"keep the original pixel", 0 means "replace with the smoothed background". The GPU side
(smooth.py) upsamples it bilinearly, which feathers the edges for free: a hard edge
would itself cost bits (a step the encoder has to code).

Why a margin: boxes come from the last detection, up to half a detection interval old,
and people move; the margin also keeps the context a detector needs around a person.
Why a head band: earlier site-video runs (RESULTS.md, 2026-11-02; memory note
site-video-roi-findings) lost small/medium helmets on NEAR workers, because large
person boxes were left out of the protected set. Here a large person's body may be
smoothed partly (body_keep < 1) to save bits, but the top 30 % (the head and helmet)
is always kept at full quality.
"""
import numpy as np


def expand(box, margin_frac, margin_px, width, height):
    """(x1, y1, x2, y2) grown by margin_frac of its own size + margin_px, clipped."""
    x1, y1, x2, y2 = box
    dx = (x2 - x1) * margin_frac + margin_px
    dy = (y2 - y1) * margin_frac + margin_px
    return (max(0.0, x1 - dx), max(0.0, y1 - dy),
            min(float(width), x2 + dx), min(float(height), y2 + dy))


def head_band(box, frac=0.30):
    """Top `frac` of a person box: where the head and the helmet are when upright."""
    x1, y1, x2, y2 = box
    return (x1, y1, x2, y1 + (y2 - y1) * frac)


def _paint(grid, box, cell, value):
    """grid = max(grid, value) over every cell the box touches (floor/ceil: cover it)."""
    x1, y1, x2, y2 = box
    c1, r1 = int(np.floor(x1 / cell)), int(np.floor(y1 / cell))
    c2, r2 = int(np.ceil(x2 / cell)), int(np.ceil(y2 / cell))
    sub = grid[max(r1, 0):max(r2, 0), max(c1, 0):max(c2, 0)]
    np.maximum(sub, value, out=sub)


def keep_map(boxes, width, height, cell=8, margin_frac=0.15, margin_px=8.0,
             head_frac=0.30, large_frac=0.40, body_keep=0.5):
    """Coarse keep map, shape (ceil(H/cell), ceil(W/cell)), float32 in [0, 1].

    boxes: iterable of (x1, y1, x2, y2) in pixels. A box is "large" when its height is
    at least large_frac of the frame height: its expanded body gets body_keep, its
    expanded head band gets 1. Other boxes get 1 everywhere (small people need every
    pixel). Overlaps take the maximum, so a head is never lowered by a neighbour."""
    grid = np.zeros((-(-height // cell), -(-width // cell)), np.float32)
    for b in boxes:
        big = (b[3] - b[1]) >= large_frac * height
        _paint(grid, expand(b, margin_frac, margin_px, width, height), cell,
               body_keep if big else 1.0)
        if big:
            hb = expand(head_band(b, head_frac), margin_frac, margin_px, width, height)
            _paint(grid, hb, cell, 1.0)
    return grid
