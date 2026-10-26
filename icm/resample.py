"""A COCOeval restricted to a resampled list of images, for bootstrapping.

The expensive step of COCO evaluation is evaluate(): matching detections to ground truth
for every (class, area bin, image). accumulate() only aggregates those per-image results.
So a bootstrap draw does NOT re-match anything: it reorders the cached per-image results
for the drawn images (repeats allowed) and re-runs accumulate().

Layout of ev.evalImgs, as pycocotools builds it:
    index = class_index * n_areas * n_images + area_index * n_images + image_index
accumulate() finds entries with that formula using the lengths in _paramsEval, so the
rebuilt list renumbers the images 0..n-1 and keeps only the requested area bins, and
both params objects are updated to match.

Keeping only the needed area bins matters: a bootstrap studies one metric (say
AP_tiny), and accumulating all six bins would cost ~6x more per draw.
"""
import copy


def resampled_eval(ev, positions, area_labels=None):
    """Shallow copy of an evaluated COCOeval covering only `positions` (and bins).

    ev:          a COCOeval after evaluate(); never modified.
    positions:   indices into ev.params.imgIds; repeats are how a bootstrap draws.
    area_labels: subset of ev.params.areaRngLbl to keep; None keeps all.
    """
    n_img = len(ev.params.imgIds)
    n_area = len(ev.params.areaRng)
    n_cat = len(ev.params.catIds) if ev.params.useCats else 1
    labels = list(ev.params.areaRngLbl)
    keep = [labels.index(lbl) for lbl in (area_labels or labels)]

    rows = []
    for k in range(n_cat):
        for a in keep:
            base = k * n_area * n_img + a * n_img
            rows.extend(ev.evalImgs[base + i] for i in positions)

    out = copy.copy(ev)                     # shares gt/dt indexes, cheap
    out.evalImgs = rows
    out.params = copy.copy(ev.params)       # never touch the original's params
    out.params.imgIds = list(range(len(positions)))
    out.params.areaRng = [ev.params.areaRng[a] for a in keep]
    out.params.areaRngLbl = [labels[a] for a in keep]
    out._paramsEval = copy.copy(out.params)
    out.eval = {}
    return out
