"""bpp_at / acc_at on a curve with a known closed form (accuracy = log2 of rate)."""
import math

import numpy as np

from icm.fixed_points import acc_at, bpp_at

RATE = np.array([0.125, 0.25, 0.5, 1.0, 2.0])
ACC = np.log2(RATE) / 10 + 0.5        # 0.2, 0.3, 0.4, 0.5, 0.6: exactly on the points


def test_measured_points_are_returned_exactly():
    assert math.isclose(acc_at(RATE, ACC, 0.5), 0.4)
    assert math.isclose(bpp_at(RATE, ACC, 0.4), 0.5)


def test_interpolation_is_monotone_and_inverse_consistent():
    r = bpp_at(RATE, ACC, 0.45)
    assert 0.5 < r < 1.0
    assert math.isclose(acc_at(RATE, ACC, r), 0.45, abs_tol=1e-9)


def test_outside_the_measured_range_is_nan_not_a_guess():
    assert math.isnan(acc_at(RATE, ACC, 4.0))
    assert math.isnan(bpp_at(RATE, ACC, 0.95))     # a saturating codec "never" gets there


def test_non_monotone_dip_is_cleaned_before_reading():
    acc = ACC.copy()
    acc[3] = 0.35                                   # dips below the cheaper point
    assert 0.5 < bpp_at(RATE, acc, 0.5) < 2.0       # still reachable via the next point
