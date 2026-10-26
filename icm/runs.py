"""Loading codec runs from disk into OperatingPoints, ready for curves and BD-rates.

Expected layout (written by scripts/codecs/* and scripts/run_detector.py):
    results/<dataset>/<codec>/<setting>/bpp.json         {image_id: bpp}
    results/<dataset>/<codec>/<setting>/dets_<tag>.json  COCO results of detector <tag>
A setting without both files is skipped with a message, never silently.

The ground truth is matched once per setting; all settings share the gt object, so
every OperatingPoint covers the same images in the same order (required by bootstrap).
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .coco_io import load_gt
from .curve import OperatingPoint
from .evaluation import Evaluation


def load_runs(results_dir, gt_path, tag):
    """{codec: [OperatingPoint, ...]} for every complete setting under results_dir."""
    gt = load_gt(gt_path)
    img_ids = sorted(gt.getImgIds())
    codecs = defaultdict(list)
    for bpp_file in sorted(Path(results_dir).glob("*/*/bpp.json")):
        setting_dir = bpp_file.parent
        dets_file = setting_dir / f"dets_{tag}.json"
        label = f"{setting_dir.parent.name}/{setting_dir.name}"
        if not dets_file.is_file():
            print(f"skip {label}: no {dets_file.name}")
            continue
        bpp = json.loads(bpp_file.read_text())
        dets = json.loads(dets_file.read_text())
        ev = Evaluation(gt, dets, img_ids=img_ids)
        per_image = np.array([bpp[str(i)] for i in img_ids])
        codecs[setting_dir.parent.name].append(OperatingPoint(label, ev, per_image))
    return dict(codecs)


def image_groups(gt_path):
    """Bootstrap group of every image (img_ids order); one group per image if absent."""
    gt = load_gt(gt_path)
    imgs = {im["id"]: im for im in gt.dataset["images"]}
    return [imgs[i].get("group", i) for i in sorted(imgs)]
