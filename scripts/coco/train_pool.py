"""A larger training pool: every val2017 image outside the val and test splits.

    python scripts/coco/train_pool.py --gt data/coco/gt_val500.json --out data/coco/gt_pool.json

Why: 300 images are few for a 13M-parameter codec, and a learned codec should see a fair
sample of scenes. Overfitting itself was NOT shown: the train/val gap in the task term
(scripts/train/task_floor.py) is about as large as its noise on 100 crops.

The val and test images keep their split and the same order among themselves, so the
fixed val crops stay the same and nothing a learned codec trains on is ever scored.
The official subset and its numbers do not change; this file only feeds finetune.py
(--gt). It is a large copy of the COCO annotations, rebuilt by this script, not tracked.
"""
import argparse
import json
from pathlib import Path

from icm.layout import posix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/coco/gt_val500.json")
    ap.add_argument("--coco", default="data/coco")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    subset = json.loads(Path(a.gt).read_text())
    full = json.loads((Path(a.coco) / "annotations" / "instances_val2017.json").read_text())
    held_out = {im["id"]: im["split"] for im in subset["images"] if im["split"] != "train"}

    images = [{"id": im["id"], "file_name": posix(Path("val2017") / im["file_name"]),
               "width": im["width"], "height": im["height"], "group": im["id"],
               "split": held_out.get(im["id"], "train")}
              for im in sorted(full["images"], key=lambda x: x["id"])]
    pool = {"images": images, "annotations": full["annotations"],
            "categories": full["categories"], "category_scheme": subset["category_scheme"]}
    Path(a.out).write_text(json.dumps(pool))
    counts = {s: sum(im["split"] == s for im in images) for s in ("train", "val", "test")}
    print(f"{counts} -> {a.out}")


if __name__ == "__main__":
    main()
