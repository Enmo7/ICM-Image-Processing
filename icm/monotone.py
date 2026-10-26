"""Cleaning a rate-accuracy curve before a BD-rate fit.

BD-rate inverts the curve: it needs bitrate as a function of accuracy. That inverse only
exists if accuracy rises with bitrate. Detection AP can dip at a higher bitrate (noise,
or a codec artefact the detector happens to like), so the raw points may not be monotonic.

Options considered:
  1. Fit anyway       -> the interpolant folds back on itself; BD-rate becomes garbage.
  2. Drop the curve   -> throws away a whole codec over one noisy point.
  3. Keep the Pareto front: a point survives only if it is more accurate than every
     cheaper point. This is what a user of the codec would actually pick, so it is the
     honest curve. Chosen; the number of dropped points is always reported.
"""
import numpy as np


def monotone_points(rate, quality):
    """(rate, quality, n_dropped) with points sorted by rate and quality strictly rising."""
    order = np.argsort(rate)
    rate = np.asarray(rate, float)[order]
    quality = np.asarray(quality, float)[order]
    keep, best = [], -np.inf
    for i, q in enumerate(quality):
        if np.isfinite(q) and q > best:     # NaN (e.g. no objects in a bin) never kept
            keep.append(i)
            best = q
    return rate[keep], quality[keep], len(rate) - len(keep)
