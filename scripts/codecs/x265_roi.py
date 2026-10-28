"""ROI oracle: x265 told where the small objects are (from the ground truth itself).

    python scripts/codecs/x265_roi.py --manifest data/real/manifest.json
        --gt data/real/gt_hardhat.json --results results/real --crfs 22 27 32 37 42 47
        --delta 6 --bins tiny small [--margin 8] [--background 0]

What it answers: how many bits could ANY size-aware method save, if it knew exactly
where the small objects were? The boxes come from the ground truth, so no real codec
can do better; the learned methods of phases G/H are judged as a fraction of this gap.
If the oracle saves little, the whole size-aware direction is not worth training.

How: every confident ground-truth box of the chosen size bins (grown by --margin
pixels, since detectors use context) gets QP - delta; the rest of the frame gets
QP + background. Offsets go through ffmpeg's addroi filter (qoffset = QP / 51, first
region wins where regions overlap, so the boxes are listed before the background). ROI
only works in x265's CRF mode, so the anchor is `x265_crf` at the same CRF values and
settings (scripts/codecs/x265.py --crfs). Named after the ground truth whose boxes it
used, e.g. `x265_crf_roi-hardhat-d6-b0-tiny-small`, because an oracle built from one
detector's pseudo-labels is a different codec from one built from another's. Frames
without a box of those bins are coded with the background offset only.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from x265 import codec_name
from x265_run import add_args, run

import icm.sizes as sizes


def boxes_by_image(gt_path, bins, margin):
    """{image_id: [(x, y, w, h), ...]} of confident boxes in the chosen size bins."""
    gt = json.loads(open(gt_path).read())
    out = defaultdict(list)
    for a in gt["annotations"]:
        if a.get("iscrowd", 0) or sizes.size_label(a["area"]) not in bins:
            continue
        x, y, w, h = a["bbox"]
        out[a["image_id"]].append((max(0.0, x - margin), max(0.0, y - margin),
                                   w + 2 * margin, h + 2 * margin))
    return out


def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--delta", type=float, default=6.0, help="QP drop inside boxes")
    ap.add_argument("--background", type=float, default=0.0, help="QP rise outside")
    ap.add_argument("--bins", nargs="+", default=["tiny", "small"])
    ap.add_argument("--margin", type=float, default=8.0, help="box growth, pixels")
    a = ap.parse_args()
    if not a.crfs:
        raise SystemExit("--crfs is required: x265 applies ROI offsets only in CRF mode")
    boxes = boxes_by_image(a.gt, a.bins, a.margin)
    source = Path(a.gt).stem.removeprefix("gt_")      # whose boxes: hardhat, val500...
    name = (codec_name(a) + f"_roi-{source}-d{a.delta:g}-b{a.background:g}-"
            + "-".join(a.bins))

    def roi_of(row):
        regions = [(x, y, w, h, -a.delta / 51) for x, y, w, h in boxes.get(row["id"], [])]
        return regions + [(0, 0, row["width"], row["height"], a.background / 51)]

    run(a, name, [(f"crf{c:02d}", f"crf={c}") for c in a.crfs], roi_of)


if __name__ == "__main__":
    main()
