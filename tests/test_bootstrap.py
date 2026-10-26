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
