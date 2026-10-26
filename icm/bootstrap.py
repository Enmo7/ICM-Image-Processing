"""Confidence interval of a BD-rate by a paired cluster bootstrap.

Why a bootstrap at all: AP_tiny on a few hundred images is noisy, and a 3% BD-rate gain
can be pure luck. The interval says whether the gain survives resampling the test set.

Why PAIRED: anchor and test are evaluated on the same drawn images in every draw, so
image difficulty cancels out (a hard draw is hard for both codecs).

Why CLUSTER: frames cut from one video, seconds apart, are near-duplicates. Resampling
single frames treats them as independent and gives intervals that are too narrow.
Resampling whole groups (a video, or a few-second segment of it) fixes that. For
VisDrone images, each image is its own group.
"""
import warnings

import numpy as np

from .bdrate import bd_rate, coverage
from .curve import check_same_images, curve


def bootstrap_bd_rate(anchor, test, metric, groups=None, n_draws=200, seed=0,
                      method="pchip"):
    """Point estimate, 95% interval and P(gain) of the BD-rate of `test` vs `anchor`.

    anchor, test: lists of OperatingPoint (one per quality setting).
    groups:       one group id per image (img_ids order); None = one group per image.
    """
    check_same_images(anchor, test)
    n_img = len(anchor[0].evaluation.img_ids)
    groups = np.arange(n_img) if groups is None else np.asarray(groups)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]

    (ra, qa), (rt, qt) = curve(anchor, metric), curve(test, metric)
    point = bd_rate(ra, qa, rt, qt, method=method)
    cover = coverage(qa, qt)                # where the BD-rate is valid; always reported

    rng = np.random.default_rng(seed)       # fixed seed: reruns give the same interval
    with warnings.catch_warnings():         # dropped-point warnings: once above is enough
        warnings.simplefilter("ignore")
        draws = [_one_draw(anchor, test, metric, members, rng, method)
                 for _ in range(n_draws)]
    draws = np.array([d for d in draws if np.isfinite(d)])  # NaN = curves did not overlap
    lo, hi = np.percentile(draws, [2.5, 97.5]) if len(draws) else (np.nan, np.nan)
    return {"metric": metric, "bd_rate": point, "ci95": [float(lo), float(hi)],
            "p_gain": float(np.mean(draws < 0)) if len(draws) else float("nan"),
            "valid_draws": int(len(draws)), "n_draws": n_draws,
            "n_groups": len(members), **cover}


def _one_draw(anchor, test, metric, members, rng, method):
    """BD-rate on one resample: draw groups with replacement, keep all their images."""
    picked = rng.integers(0, len(members), len(members))
    positions = np.concatenate([members[i] for i in picked])
    return bd_rate(*curve(anchor, metric, positions), *curve(test, metric, positions),
                   method=method)
