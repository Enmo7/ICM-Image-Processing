"""Bootstrap of BD-rate on synthetic codecs with a known gap.

Two synthetic "codecs" lose a known share of tiny objects at each bitrate. The test codec
reaches the same accuracies as the anchor at half the bits, so BD-rate must be -50%
and every bootstrap draw must agree (the gap is exact, not noisy).
"""
import math

import numpy as np

from icm.bootstrap import bootstrap_bd_rate
from icm.curve import OperatingPoint
from icm.evaluation import Evaluation
from synth import detections, make_gt

N = 20
RATES = [0.1, 0.2, 0.4, 0.8]
LOST = [12, 8, 4, 1]                     # images whose tiny object is lost, per rate


def _codec(gt, rate_scale):
    points = []
    for rate, lost in zip(RATES, LOST):
        dets = detections(gt)
        dets = [d for d in dets
                if not (d["bbox"][2] == 10 and d["image_id"] <= lost)]
        ev = Evaluation(gt, dets)
        points.append(OperatingPoint(f"r{rate}", ev, np.full(N, rate * rate_scale)))
    return points


def test_half_rate_codec_gives_minus_50_with_tight_interval():
    gt = make_gt(N)
    out = bootstrap_bd_rate(_codec(gt, 1.0), _codec(gt, 0.5), "AP_tiny", n_draws=30)
    assert math.isclose(out["bd_rate"], -50.0, abs_tol=1e-6)
    assert out["p_gain"] == 1.0
    assert out["ci95"][1] < 0


def test_groups_reduce_the_number_of_resampling_units():
    gt = make_gt(N)
    groups = np.repeat(np.arange(4), N // 4)        # 4 "videos" of 5 frames each
    out = bootstrap_bd_rate(_codec(gt, 1.0), _codec(gt, 0.5), "AP_tiny",
                            groups=groups, n_draws=10)
    assert out["n_groups"] == 4


def test_983_interval_is_the_bonferroni_quantiles(monkeypatch):
    """ci983 = the two-sided 1 - 0.05/3 interval of the draws (rules/video_w2_q3.yaml):
    draws replaced by the known values 1..1200, the BD-rate machinery stubbed out."""
    from types import SimpleNamespace
    import icm.bootstrap as b
    vals = iter([0.0] + list(range(1, 1201)))           # point estimate, then the draws
    monkeypatch.setattr(b, "check_same_images", lambda a, t: None)
    monkeypatch.setattr(b, "curve", lambda *a, **k: (None, None))
    monkeypatch.setattr(b, "coverage", lambda qa, qt: {})
    monkeypatch.setattr(b, "bd_rate", lambda *a, **k: float(next(vals)))
    pts = [SimpleNamespace(evaluation=SimpleNamespace(img_ids=list(range(10))))]
    out = b.bootstrap_bd_rate(pts, pts, "AP_all", n_draws=1200)
    alpha = 0.05 / 3
    want = np.quantile(np.arange(1, 1201), [alpha / 2, 1 - alpha / 2])
    assert np.allclose(out["ci983"], want)
    assert out["ci983"][0] < out["ci95"][0] and out["ci983"][1] > out["ci95"][1]
