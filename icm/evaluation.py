"""Evaluation of one codec operating point: detections on decoded images vs ground truth.

Usage:
    ev = Evaluation(gt_json_or_dict, detections)
    ev.metrics()                  # every image once
    ev.metrics(positions=[...])   # a bootstrap draw (indices into ev.img_ids)

Choices, and why:
- Size bins come from icm.sizes (tiny / small / coco_small / medium / large). Ground
  truth areas MUST be box areas in original-image pixels, because pycocotools bins the
  ground truth by its "area" field, not by the box.
- maxDets goes up to 500: VisDrone frames hold hundreds of objects, and capping at 100
  would cut recall for reasons unrelated to compression.
- iscrowd=1 ground truth acts as an "ignore" region: detections matched to it are
  neither true nor false positives (used for VisDrone ignored regions and for the
  uncertain band of pseudo-labels).
"""
from pycocotools.cocoeval import COCOeval

from .ap_readout import read_metrics
from .coco_io import load_detections, load_gt, quiet
from .resample import resampled_eval
from .sizes import SIZE_BINS

MAX_DETS = [1, 10, 100, 500]


class Evaluation:
    def __init__(self, gt, detections, img_ids=None, cat_ids=None):
        self.gt = load_gt(gt)
        # Sorted ids: a fixed order lets several codecs share the same bootstrap draws.
        self.img_ids = sorted(img_ids if img_ids is not None else self.gt.getImgIds())
        dt = load_detections(self.gt, detections)
        with quiet():
            ev = COCOeval(self.gt, dt, "bbox")
            ev.params.imgIds = self.img_ids
            if cat_ids is not None:
                ev.params.catIds = sorted(cat_ids)
            ev.params.maxDets = MAX_DETS
            ev.params.areaRng = [list(r) for r in SIZE_BINS.values()]
            ev.params.areaRngLbl = list(SIZE_BINS.keys())
            ev.evaluate()               # the costly matching, done exactly once
        self._ev = ev

    def metrics(self, positions=None, area_labels=None):
        """AP / AR per size bin, over all images or over a bootstrap draw.

        area_labels limits a bootstrap draw to the bins it needs (faster).
        """
        if positions is None and area_labels is None:
            ev = self._ev
        else:
            if positions is None:
                positions = range(len(self.img_ids))
            ev = resampled_eval(self._ev, list(positions), area_labels)
        with quiet():
            ev.accumulate()
        return read_metrics(ev)
