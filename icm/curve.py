"""A codec's rate-accuracy curve: one OperatingPoint per quality setting (QP, lambda...).

Each point keeps the per-image bitrate, not just the mean, because a bootstrap draw must
recompute the bitrate over exactly the images it drew (paired with the accuracy).

Bitrate is bits per pixel of the ORIGINAL image size, even when a codec downscales
before coding: otherwise downscaling would look free.
"""
from dataclasses import dataclass

import numpy as np

from .evaluation import Evaluation


@dataclass
class OperatingPoint:
    label: str                 # e.g. "x265_qp32" or "cheng_q3"
    evaluation: Evaluation     # detections on the decoded images, already matched
    bpp: np.ndarray            # bits per pixel, one per image, in evaluation.img_ids order

    def __post_init__(self):
        self.bpp = np.asarray(self.bpp, float)
        if len(self.bpp) != len(self.evaluation.img_ids):
            raise ValueError(f"{self.label}: {len(self.bpp)} bpp values for "
                             f"{len(self.evaluation.img_ids)} images")


def curve(points, metric, positions=None):
    """(rates, accuracies) of a codec, over all images or over a bootstrap draw.

    metric:    a key of Evaluation.metrics(), e.g. "AP_tiny".
    positions: image indices (repeats allowed); None = every image once.
    """
    bin_label = metric.split("_", 1)[1]          # "AP50_tiny" -> "tiny"
    rates, accs = [], []
    for p in points:
        if positions is None:
            rates.append(p.bpp.mean())
            accs.append(p.evaluation.metrics()[metric])
        else:
            rates.append(p.bpp[positions].mean())
            accs.append(p.evaluation.metrics(positions, [bin_label])[metric])
    return np.array(rates), np.array(accs)


def check_same_images(*codecs):
    """Every point of every codec must cover the same images in the same order."""
    ref = codecs[0][0].evaluation.img_ids
    for points in codecs:
        for p in points:
            if p.evaluation.img_ids != ref:
                raise ValueError(f"{p.label} covers a different image set")
