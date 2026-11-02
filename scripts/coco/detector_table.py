"""AP per size bin of several detectors on the uncompressed COCO subset, at two input sizes.

    python scripts/coco/detector_table.py --weights yolo26m=weights/yolo26m.pt
        yolo11m=yolo11m.pt --gt data/coco/gt_val500.json --data data/coco

Why: the frozen detector is a choice, and this is the neutral evidence for it: accuracy
before any compression, so the choice cannot favour one codec. No intervals here; for
those use detector_difference.py on the two finalists.
"""
import argparse
import json
from pathlib import Path

from icm.categories import category_id
from icm.coco_io import load_gt
from icm.detect import Detector, DetectorConfig
from icm.evaluation import Evaluation


def scored(weights, imgsz, gt, paths, cats, ids):
    """AP per bin of one detector at one input size."""
    det = Detector(DetectorConfig(weights, imgsz=imgsz))
    # Batch 2 at 1280: the GPU is shared with a live pipeline on this machine.
    found = det(list(paths), batch=8 if imgsz == 640 else 2)
    rows = [{"image_id": paths[p], "category_id": category_id(c, "coco91"),
             "bbox": [x, y, w, h], "score": s}
            for p, boxes in found for x, y, w, h, s, c in boxes
            if category_id(c, "coco91") in cats]
    return Evaluation(gt, rows, img_ids=ids).metrics()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True, help="name=path, one per detector")
    ap.add_argument("--gt", required=True)
    ap.add_argument("--data", required=True, help="root the gt's file_name is relative to")
    ap.add_argument("--sizes", nargs="+", type=int, default=[640, 1280])
    args = ap.parse_args()

    raw = json.loads(Path(args.gt).read_text())
    gt = load_gt(args.gt)
    ids = sorted(im["id"] for im in raw["images"])
    paths = {str(Path(args.data) / im["file_name"]): im["id"] for im in raw["images"]}
    cats = {c["id"] for c in raw["categories"]}

    bins = ["all", "tiny", "small", "coco_small", "medium", "large"]
    print("| Detector | Input | " + " | ".join(bins) + " |")
    print("| --- | --- |" + " --- |" * len(bins))
    for item in args.weights:
        name, weights = item.split("=", 1)
        for imgsz in args.sizes:
            m = scored(weights, imgsz, gt, paths, cats, ids)
            cells = " | ".join(f"{m['AP_' + b]:.3f}" for b in bins)
            print(f"| {name} | {imgsz} | {cells} |", flush=True)


if __name__ == "__main__":
    main()
