"""A fixed, documented subset of COCO val2017: the course's official protocol.

    python scripts/coco/subset.py --n 500 --seed 0 --name val500 [--coco data/coco]
        [--fractions 0.6 0.2 0.2]

Why a subset: the project rules fix a compute budget (8 cores, 16 GB, <= 8 GB VRAM) and
require the subset size, selection method and seed to be reported. The method here is
the simplest defensible one: sort all val2017 image ids, draw `n` without replacement
with numpy's default_rng(seed). Nothing about content (object count, size) is used, so
the subset is an unbiased sample of val2017 and the published COCO numbers of the
frozen detector stay a valid reference.

Why a split: a learned codec trained on an image must not be tested on it. The drawn
images are assigned, in draw order, to train / val / test by --fractions; the frozen
detector itself never trains on any of them. Classical codecs and the ROI oracle learn
nothing, so they may use all images (narrower intervals); any comparison that includes
a learned codec must use --split test in scripts/evaluate_curves.py.

Outputs (both tracked in git, they are a few hundred KB of numbers):
    data/coco/manifest_<name>.json   rows: id, file, width, height, group (= id), split
    data/coco/gt_<name>.json         COCO annotations of those images, plus the
                                     "subset" block (n, seed, method, fractions) and
                                     category_scheme = "coco91"
"""
import argparse
import json
from pathlib import Path

import numpy as np

from icm.gt_stats import describe
from icm.layout import posix
from icm.provenance import provenance

SPLITS = ("train", "val", "test")


def draw_ids(all_ids, n, seed):
    """`n` image ids drawn without replacement from the sorted id list."""
    ids = np.array(sorted(all_ids))
    return [int(i) for i in np.random.default_rng(seed).choice(ids, n, replace=False)]


def split_of(k, n, fractions):
    """Split of the k-th drawn image: the first fractions[0]*n go to train, and so on."""
    bounds = np.cumsum(fractions) * n
    return SPLITS[int(np.searchsorted(bounds, k, side="right"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", default="data/coco", help="holds val2017/ and annotations/")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None, help="default val<n>")
    ap.add_argument("--fractions", type=float, nargs=3, default=[0.6, 0.2, 0.2])
    a = ap.parse_args()
    name = a.name or f"val{a.n}"
    coco = Path(a.coco)
    full = json.loads((coco / "annotations" / "instances_val2017.json").read_text())

    chosen = draw_ids([im["id"] for im in full["images"]], a.n, a.seed)
    split = {img_id: split_of(k, a.n, a.fractions) for k, img_id in enumerate(chosen)}
    images = [im for im in full["images"] if im["id"] in split]
    rows = [{"id": im["id"], "file": posix(Path("val2017") / im["file_name"]),
             "width": im["width"], "height": im["height"], "group": im["id"],
             "split": split[im["id"]]} for im in sorted(images, key=lambda x: x["id"])]
    gt = {"images": [{"id": r["id"], "file_name": r["file"], "width": r["width"],
                      "height": r["height"], "group": r["group"], "split": r["split"]}
                     for r in rows],
          "annotations": [x for x in full["annotations"] if x["image_id"] in split],
          "categories": full["categories"], "category_scheme": "coco91",
          "subset": {"source": "COCO val2017", "n": a.n, "seed": a.seed,
                     "method": "numpy default_rng(seed).choice over sorted ids, "
                               "no replacement; splits assigned in draw order",
                     "fractions": dict(zip(SPLITS, a.fractions))},
          "provenance": provenance(vars(a))}
    (coco / f"manifest_{name}.json").write_text(json.dumps(rows, indent=1))
    (coco / f"gt_{name}.json").write_text(json.dumps(gt))
    counts = {s: sum(r["split"] == s for r in rows) for s in SPLITS}
    print(describe(gt), f"\nsplits {counts} -> {coco / f'gt_{name}.json'}")


if __name__ == "__main__":
    main()
