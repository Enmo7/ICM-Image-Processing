"""A fixed subset of VisDrone2019-DET val, labelled in COCO category ids.

    python scripts/visdrone/subset.py --n 60 --seed 0 [--root data/visdrone]

Why: the COCO subset holds few tiny objects; VisDrone (drone views of streets) is
almost all tiny and small objects, the stress test promised in M1. Nothing is trained
on it: the COCO-pretrained detector and the COCO-trained codecs are applied as they
are (zero-shot), so every image is a test image.

Selection: sort the image names, draw n without replacement with default_rng(seed),
the rule of scripts/coco/subset.py. n is small because the learned codec codes a
1.5-2 Mpixel VisDrone image about 6x slower than a COCO image, on CPU.

Classes. The COCO detector knows 6 of VisDrone's 10 classes. Mapping (VisDrone -> COCO):
pedestrian, people -> person (1); bicycle -> bicycle (2); car -> car (3);
motor -> motorcycle (4); bus -> bus (6); truck -> truck (8).
Ignored, as iscrowd boxes (detections on them are neither right nor wrong):
- van: a COCO detector calls a van "car" or "truck" and both are defensible, so a van
  box is an ignore box for car, truck and bus;
- tricycle, awning-tricycle, "others", VisDrone's own ignored regions (class 0) and any
  box flagged score 0: no COCO class, so an ignore box for all six classes.
COCOeval matches ignore boxes per class, hence one copy per class.

Outputs: data/visdrone/manifest_<name>.json (rows like COCO's, split "test") and
data/visdrone/gt_<name>.json (category_scheme "coco91", "subset" block).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

KEEP = {1: 1, 2: 1, 3: 2, 4: 3, 10: 4, 9: 6, 6: 8}
NAMES = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}
VAN_IGNORE = (3, 6, 8)


def boxes_of(lines, image_id, start):
    """COCO annotations of one VisDrone annotation file; ids from `start`."""
    out = []
    for line in lines:
        f = [int(v) for v in line.strip().rstrip(",").split(",")[:8]]
        x, y, w, h, flag, cls = f[:6]
        if w <= 0 or h <= 0:
            continue
        if flag == 1 and cls in KEEP:
            cats, crowd = [KEEP[cls]], 0
        else:
            cats, crowd = (VAN_IGNORE if flag == 1 and cls == 5 else list(NAMES)), 1
        for c in cats:
            out.append({"id": start + len(out), "image_id": image_id, "category_id": c,
                        "bbox": [x, y, w, h], "area": float(w * h), "iscrowd": crowd})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/visdrone")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    src = root / "VisDrone2019-DET-val"
    names = sorted(p.stem for p in (src / "images").glob("*.jpg"))
    drawn = np.random.default_rng(a.seed).choice(len(names), a.n, replace=False)
    name = a.name or f"val{a.n}"
    rows, anns = [], []
    for image_id, k in enumerate(sorted(int(i) for i in drawn), start=1):
        stem = names[k]
        h, w = cv2.imread(str(src / "images" / f"{stem}.jpg")).shape[:2]
        rows.append({"id": image_id, "file": f"VisDrone2019-DET-val/images/{stem}.jpg",
                     "width": w, "height": h, "group": image_id, "split": "test"})
        lines = (src / "annotations" / f"{stem}.txt").read_text().splitlines()
        anns += boxes_of([l for l in lines if l.strip()], image_id, len(anns) + 1)
    gt = {"images": [{"file_name": r["file"], **r} for r in rows], "annotations": anns,
          "categories": [{"id": c, "name": n} for c, n in NAMES.items()],
          "category_scheme": "coco91",
          "subset": {"source": "VisDrone2019-DET val", "n": a.n, "seed": a.seed,
                     "method": "sorted names, numpy default_rng(seed).choice"}}
    (root / f"manifest_{name}.json").write_text(json.dumps(rows, indent=0))
    (root / f"gt_{name}.json").write_text(json.dumps(gt))
    kept = sum(1 for x in anns if not x["iscrowd"])
    print(f"{len(rows)} images, {kept} objects, {len(anns) - kept} ignore boxes -> {root}")


if __name__ == "__main__":
    main()
