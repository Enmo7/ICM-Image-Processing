"""Two readings of a rate-accuracy curve that a BD-rate cannot give.

BD-rate averages the bitrate gap over the accuracy range two codecs share, so it says
nothing about the region one codec never reaches, and it hides WHERE a gain happens.
Two fixed-point numbers complete the picture:

- bpp_at(acc_target):   bits needed to reach a target accuracy, e.g. 90% of the AP the
                        detector gets on the uncompressed images. "What does it cost to
                        keep the tiny objects?" NaN if the codec never gets there, which
                        is itself the finding (a downscaled codec capped at AP_tiny 0.56).
- acc_at(bpp_target):   accuracy at a fixed budget, e.g. 0.3 bpp, where JPEG collapses.

Both interpolate with PCHIP on the Pareto-cleaned curve (same as the BD-rate) and never
extrapolate: a target outside the measured range gives NaN, not a guess.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from .monotone import monotone_points


def acc_at(rate, acc, bpp_target):
    """Accuracy of the (cleaned) curve at `bpp_target`; NaN outside the measured rates."""
    r, q, _ = monotone_points(rate, acc)
    if len(r) < 2 or not (r.min() <= bpp_target <= r.max()):
        return float("nan")
    return float(PchipInterpolator(r, q)(bpp_target))


def bpp_at(rate, acc, acc_target):
    """Bits per pixel at which the (cleaned) curve reaches `acc_target`; NaN if never."""
    r, q, _ = monotone_points(rate, acc)
    if len(r) < 2 or not (q.min() <= acc_target <= q.max()):
        return float("nan")
    f = PchipInterpolator(r, q)
    i = int(np.searchsorted(q, acc_target))         # bracket between measured points
    lo, hi = r[max(i - 1, 0)], r[min(i, len(r) - 1)]
    if lo == hi:
        return float(lo)
    return float(brentq(lambda x: f(x) - acc_target, lo, hi))
