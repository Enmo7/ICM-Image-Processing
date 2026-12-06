"""Pilot v2 labels in parts, as pure functions (tests/test_pilot2.py).

Why parts: v2 judges all 60 min (24 ten-minute videos, 14400 sampled 1080p frames).
frames.py stores each sampled frame as a PNG (~3 MB) for make_pseudo_gt.py, ~43 GB at
once, and F: has ~14 GB free after the recording. So the labels are made one
recording segment at a time (the 4 cameras' `_NN`, ~2400 PNGs, ~7 GB), the PNGs of a
part deleted once both judges have labelled it, and the parts merged into the one
label file per judge that judge.py, q3_merge.py and pilot_ap.py read.
Same labels: the judge labels each frame on its own (make_pseudo_gt.build: one image
in, its boxes out; conf >= 0.5 label, 0.25-0.5 ignore), so a part's labels are the
labels a single run would give those frames; only annotation ids are renumbered.
The ids of the images are the full manifest's (frames.rows_of order, from 1), set
before any part is made, so every part's images keep their final ids.
"""


def parts_by_segment(aliases):
    """[(segment, [aliases of that segment])] in segment order: 'cam101_03' -> '03'."""
    segs = sorted({a.rsplit("_", 1)[1] for a in aliases})
    return [(s, [a for a in aliases if a.rsplit("_", 1)[1] == s]) for s in segs]


SAME = ("detector", "pseudo_label", "categories", "category_scheme")


def merge_gt(parts):
    """One COCO label dict from parts of the same judge run (settings asserted equal).
    Images keep their ids (must be disjoint); annotations get ids 1.. in part order."""
    if not parts:
        raise ValueError("no parts")
    for k in SAME:
        if any(p.get(k) != parts[0].get(k) for p in parts):
            raise ValueError(f"parts differ in {k}")
    images = [im for p in parts for im in p["images"]]
    ids = [im["id"] for im in images]
    if len(set(ids)) != len(ids):
        raise ValueError("an image id appears in two parts")
    anns = [dict(a, id=k) for k, a in
            enumerate((a for p in parts for a in p["annotations"]), start=1)]
    out = {k: parts[0][k] for k in SAME if k in parts[0]}
    out.update(images=sorted(images, key=lambda im: im["id"]), annotations=anns,
               provenance=[p.get("provenance") for p in parts])
    return out
