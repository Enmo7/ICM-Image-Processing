"""Loading ground truth and detections into pycocotools objects.

pycocotools prints progress lines on every load and evaluation; `quiet()` swallows them so
the harness output stays readable. Everything else here is a thin, explicit wrapper so the
rest of the code never has to remember pycocotools' quirks.
"""
import contextlib
import copy
import io

from pycocotools.coco import COCO


@contextlib.contextmanager
def quiet():
    """Silence pycocotools' print() calls inside the `with` block."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def load_gt(gt):
    """Return a COCO object built from a path, a dict, or an existing COCO object.

    A dict is deep-copied so the caller's data is never mutated by createIndex().
    """
    if isinstance(gt, COCO):
        return gt
    with quiet():
        if isinstance(gt, dict):
            coco = COCO()
            coco.dataset = copy.deepcopy(gt)
            coco.createIndex()
            return coco
        return COCO(str(gt))


def load_detections(gt, detections):
    """Detections (list of COCO result dicts) as a COCO object tied to `gt`.

    pycocotools' loadRes() fails on an empty list, but "the codec destroyed every object"
    is a legitimate result, so an empty list gets an empty result set instead.
    """
    with quiet():
        if len(detections):
            return gt.loadRes(list(detections))
        res = COCO()
        res.dataset = {"images": gt.dataset["images"],
                       "categories": gt.dataset["categories"],
                       "annotations": []}
        res.createIndex()
        return res
