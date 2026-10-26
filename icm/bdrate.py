"""Bjontegaard delta rate (BD-rate) with task accuracy as the quality axis.

BD-rate answers: "at the same accuracy, how many % more (or fewer) bits does the test
codec spend than the anchor?" Negative = the test codec saves bits.

Method (Bjontegaard, VCEG-M33, with the PCHIP variant used by JVET/MPEG VCM):
  1. Work in log10(bitrate), so the result is a relative (%) difference.
  2. Interpolate log-rate as a function of accuracy, for each codec.
  3. Integrate both over the accuracy range the two curves SHARE (no extrapolation).
  4. Average gap = (test integral - anchor integral) / range width -> back to %.

PCHIP vs cubic: the original cubic fit can overshoot between points and needs 4 points
per curve; PCHIP is shape-preserving and works from 2. PCHIP is the default; "cubic" is
kept to compare with older papers.
"""
import warnings

import numpy as np
from scipy.interpolate import PchipInterpolator

from .monotone import monotone_points


def bd_rate(rate_anchor, q_anchor, rate_test, q_test, method="pchip"):
    """BD-rate in percent; NaN when the two curves share no accuracy range."""
    ra, qa, dropped_a = monotone_points(rate_anchor, q_anchor)
    rt, qt, dropped_t = monotone_points(rate_test, q_test)
    if dropped_a or dropped_t:
        warnings.warn(f"non-monotonic points dropped: anchor {dropped_a}, "
                      f"test {dropped_t}", stacklevel=2)
    if len(qa) < 2 or len(qt) < 2:
        return float("nan")
    lo, hi = max(qa.min(), qt.min()), min(qa.max(), qt.max())   # shared range only
    if hi <= lo:
        return float("nan")
    ia = _integral(qa, np.log10(ra), lo, hi, method)
    it = _integral(qt, np.log10(rt), lo, hi, method)
    avg_log_gap = (it - ia) / (hi - lo)
    return float((10 ** avg_log_gap - 1) * 100)


def coverage(q_anchor, q_test):
    """Accuracy range the BD-rate is computed over, and each curve's best accuracy.

    Always report this next to a BD-rate. If one codec saturates early (e.g. a
    downscaled codec that never exceeds AP_tiny 0.56 while the anchor reaches 0.95),
    the shared range covers only the low-accuracy region, and a "gain" there can hide a
    codec that cannot reach useful accuracy at any bitrate.
    """
    qa = np.asarray(q_anchor, float)
    qt = np.asarray(q_test, float)
    qa, qt = qa[np.isfinite(qa)], qt[np.isfinite(qt)]
    if not len(qa) or not len(qt):
        return {"range": [float("nan")] * 2, "max_anchor": float("nan"),
                "max_test": float("nan")}
    lo, hi = max(qa.min(), qt.min()), min(qa.max(), qt.max())
    return {"range": [float(lo), float(hi)], "max_anchor": float(qa.max()),
            "max_test": float(qt.max())}


def _integral(q, log_rate, lo, hi, method):
    """Integral of log-rate over accuracy in [lo, hi] for one curve."""
    if method == "pchip":
        return float(PchipInterpolator(q, log_rate).integrate(lo, hi))
    if method == "cubic":
        if len(q) < 4:
            raise ValueError("cubic BD-rate needs at least 4 points per curve")
        poly = np.polyint(np.polyfit(q, log_rate, 3))
        return float(np.polyval(poly, hi) - np.polyval(poly, lo))
    raise ValueError(f"unknown method {method!r}")
