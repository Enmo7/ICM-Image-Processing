"""Loading codec runs from disk into OperatingPoints, ready for curves and BD-rates.

Expected layout (written by scripts/codecs/* and scripts/detect_all.py):
    results/<dataset>/<codec>/<setting>/bpp.json         {image_id: bpp}
    results/<dataset>/<codec>/<setting>/dets_<tag>.json  COCO results of detector <tag>
A setting without both files is skipped with a message, never silently.

The ground truth is matched once per setting; all settings share the gt object, so
every OperatingPoint covers the same images in the same order (required by bootstrap).

Two filters keep evaluation cheap and honest:
- codecs: names to load (None = all). Matching is the slow step, so a study comparing
  three codecs should not match thirteen.
- split:  "train", "val" or "test" of a COCO subset (None = every image). Classical
  codecs and the oracle learn nothing, so all images are valid for them; a learned
  codec must be compared on "test" only.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .coco_io import load_gt
from .curve import OperatingPoint
from .evaluation import Evaluation


def image_ids(gt, split=None):
    """Sorted image ids of a COCO object, optionally limited to one split."""
    return sorted(im["id"] for im in gt.dataset["images"]
                  if split is None or im.get("split") == split)


def load_runs(results_dir, gt_path, tag, codecs=None, split=None):
    """{codec: [OperatingPoint, ...]} for every complete setting under results_dir."""
    gt = load_gt(gt_path)
    img_ids = image_ids(gt, split)
    if not img_ids:
        raise ValueError(f"no images in split {split!r}")
    runs = defaultdict(list)
    for bpp_file in sorted(Path(results_dir).glob("*/*/bpp.json")):
        setting_dir = bpp_file.parent
        codec = setting_dir.parent.name
        if codecs is not None and codec not in codecs:
            continue
        dets_file = setting_dir / f"dets_{tag}.json"
        label = f"{codec}/{setting_dir.name}"
        if not dets_file.is_file():
            print(f"skip {label}: no {dets_file.name}")
            continue
        bpp = json.loads(bpp_file.read_text())
        dets = json.loads(dets_file.read_text())
        ev = Evaluation(gt, dets, img_ids=img_ids)
        per_image = np.array([bpp[str(i)] for i in img_ids])
        runs[codec].append(OperatingPoint(label, ev, per_image))
    return dict(runs)


def image_groups(gt_path, split=None):
    """Bootstrap group of every image (image_ids order); one group per image if absent."""
    gt = load_gt(gt_path)
    imgs = {im["id"]: im for im in gt.dataset["images"]}
    return [imgs[i].get("group", i) for i in image_ids(gt, split)]
