"""Regions for one video chunk, from the light detector's boxes on the chunk's first frame.

A box of the chosen size bins is grown by `margin` pixels, since the person moves during
the chunk and detectors use context. The offsets follow the rules in x265_roi.py: first
region wins, so boxes come before the background, and qoffset x 51 = QP units.
"""
import json
from collections import defaultdict
from pathlib import Path

import icm.sizes as sizes


def chunk_boxes(chunks_manifest, boxes_file, bins, margin):
    """{(video, start frame): [(x, y, w, h), ...]} from the light detector's output."""
    rows = {r["id"]: r for r in json.loads(Path(chunks_manifest).read_text())}
    out = defaultdict(list)
    for a in json.loads(Path(boxes_file).read_text())["annotations"]:
        if a.get("iscrowd", 0) or sizes.size_label(a["area"]) not in bins:
            continue
        x, y, w, h = a["bbox"]
        r = rows[a["image_id"]]
        out[r["video"], r["frame"]].append((max(0.0, x - margin), max(0.0, y - margin),
                                            w + 2 * margin, h + 2 * margin))
    return out


def regions(boxes, row, setting):
    """ROI list of one chunk, or None for the plain anchor. setting: (delta, background)."""
    if setting is None:
        return None
    d, b = setting
    return [(x, y, w, h, -d / 51) for x, y, w, h in boxes] + [
        (0, 0, row["width"], row["height"], b / 51)]
