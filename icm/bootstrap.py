"""Confidence interval of a BD-rate by a paired cluster bootstrap.

Why a bootstrap at all: AP_tiny on a few hundred images is noisy, and a 3% BD-rate gain
can be pure luck. The interval says whether the gain survives resampling the test set.

Why PAIRED: anchor and test are evaluated on the same drawn images in every draw, so
image difficulty cancels out (a hard draw is hard for both codecs). The same draws can
(and should) be reused across every codec and metric of one study: make_draws() once,
then pass `draws` to every bootstrap_bd_rate() call. Two codecs' intervals are then
comparable draw by draw, not just in distribution.

Why CLUSTER: frames cut from one video, seconds apart, are near-duplicates. Resampling
single frames treats them as independent and gives intervals that are too narrow.
Resampling whole groups (a video, or a few-second segment of it) fixes that. For
COCO / VisDrone images, each image is its own group.
"""
import warnings

import numpy as np

from .bdrate import bd_rate, coverage
from .curve import check_same_images, curve


def make_draws(n_images, groups=None, n_draws=200, seed=0):
    """(draws, n_groups): `n_draws` position arrays, groups drawn with replacement.

    groups: one group id per image (img_ids order); None = one group per image.
    The fixed seed makes reruns give the same draws, hence the same interval.
    """
    groups = np.arange(n_images) if groups is None else np.asarray(groups)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_draws):
        picked = rng.integers(0, len(members), len(members))
        out.append(np.concatenate([members[i] for i in picked]))
    return out, len(members)


def bootstrap_bd_rate(anchor, test, metric, groups=None, n_draws=200, seed=0,
                      method="pchip", draws=None):
    """Point estimate, 95% interval and P(gain) of the BD-rate of `test` vs `anchor`.

    anchor, test: lists of OperatingPoint (one per quality setting).
    draws:        output of make_draws(); built here from groups/n_draws/seed if None.
    """
    check_same_images(anchor, test)
    n_img = len(anchor[0].evaluation.img_ids)
    if draws is None:
        draws, n_groups = make_draws(n_img, groups, n_draws, seed)
    else:
        n_groups = len(np.unique(groups)) if groups is not None else n_img

    (ra, qa), (rt, qt) = curve(anchor, metric), curve(test, metric)
    point = bd_rate(ra, qa, rt, qt, method=method)
    cover = coverage(qa, qt)                # where the BD-rate is valid; always reported

    with warnings.catch_warnings():         # dropped-point warnings: once above is enough
        warnings.simplefilter("ignore")
        values = [bd_rate(*curve(anchor, metric, pos), *curve(test, metric, pos),
                          method=method) for pos in draws]
    values = np.array([v for v in values if np.isfinite(v)])   # NaN = no overlap
    lo, hi = np.percentile(values, [2.5, 97.5]) if len(values) else (np.nan, np.nan)
    # 98.3% = 1 - 0.05/3: the Bonferroni interval of rules/video_w2_q3.yaml (3 arms)
    # (two-sided: 0.05/3/2 = 0.833% in each tail)
    b = (np.percentile(values, [250 / 3 / 100, 100 - 250 / 3 / 100]) if len(values)
         else (np.nan, np.nan))
    return {"metric": metric, "bd_rate": point, "ci95": [float(lo), float(hi)],
            "ci983": [float(b[0]), float(b[1])],
            "p_gain": float(np.mean(values < 0)) if len(values) else float("nan"),
            "valid_draws": int(len(values)), "n_draws": len(draws),
            "n_groups": int(n_groups), **cover}
