"""How many labelled objects fall inside the boxes the encoder would protect?

    python scripts/real/box_coverage.py --gt data/real/gt_yolo11m_person.json

A predicted-ROI codec can only help an object that lies inside a protected box, so this
explains its per-bin gains. An object counts as covered when its centre is inside a box
from the same selection the encoder used: person boxes of the tiny/small/medium bins,
grown by 8 pixels. Reported for the one-second chunk boxes (video) and the same-frame
boxes (frame by frame). Prints counts per size bin of the labelled object.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import icm.sizes as sizes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codecs"))
from video_chunks import chunk_index, plan_chunks   # noqa: E402
from video_roi import chunk_boxes                   # noqa: E402

BINS = ("tiny", "small", "medium")
MARGIN = 8


def chunk_start(frame):
    """First frame of the chunk holding `frame`: the key chunk_boxes() uses."""
    return plan_chunks(frame + 1)[chunk_index(frame)][0]


def frame_boxes(path):
    """{image id: boxes} from the same-frame detector, selected and grown like the encoder."""
    out = defaultdict(list)
    for a in json.loads(Path(path).read_text())["annotations"]:
        if not a.get("iscrowd", 0) and sizes.size_label(a["area"]) in BINS:
            x, y, w, h = a["bbox"]
            out[a["image_id"]].append((x - MARGIN, y - MARGIN, w + 2 * MARGIN, h + 2 * MARGIN))
    return out


def covered(box, rois):
    """True when the centre of `box` lies inside one of `rois`."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    return any(rx <= cx <= rx + rw and ry <= cy <= ry + rh for rx, ry, rw, rh in rois)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--manifest", default="data/real/manifest.json")
    ap.add_argument("--chunks", default="data/real/chunks/manifest.json")
    ap.add_argument("--chunk-boxes", default="data/real/chunks/boxes_yolo26s_640.json")
    ap.add_argument("--frame-boxes", default="data/real/boxes_yolo11s_640.json")
    args = ap.parse_args()

    rows = {r["id"]: r for r in json.loads(Path(args.manifest).read_text())}
    by_chunk = chunk_boxes(args.chunks, args.chunk_boxes, BINS, MARGIN)
    by_frame = frame_boxes(args.frame_boxes)

    counts = defaultdict(lambda: [0, 0, 0])
    for a in json.loads(Path(args.gt).read_text())["annotations"]:
        if a.get("iscrowd", 0):
            continue
        r = rows[a["image_id"]]
        c = counts[sizes.size_label(a["area"])]
        c[0] += 1
        c[1] += covered(a["bbox"], by_chunk.get((r["video"], chunk_start(r["frame"])), []))
        c[2] += covered(a["bbox"], by_frame.get(a["image_id"], []))

    print("| Object size | Objects | In a chunk box | In a same-frame box |")
    print("| --- | --- | --- | --- |")
    for label, (n, chunk, frame) in sorted(counts.items()):
        print(f"| {label} | {n} | {chunk / n:.1%} | {frame / n:.1%} |")


if __name__ == "__main__":
    main()
