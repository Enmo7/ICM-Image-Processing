"""BD-rate checked on curves whose answer is known in closed form."""
import math

import numpy as np
import pytest

from icm.bdrate import bd_rate, coverage
from icm.monotone import monotone_points

RATE = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
ACC = np.array([0.10, 0.18, 0.25, 0.30, 0.33])


@pytest.mark.parametrize("method", ["pchip", "cubic"])
def test_identical_curves_give_zero(method):
    assert abs(bd_rate(RATE, ACC, RATE, ACC, method)) < 1e-9


@pytest.mark.parametrize("method", ["pchip", "cubic"])
def test_half_the_bits_at_every_accuracy_gives_minus_50(method):
    assert math.isclose(bd_rate(RATE, ACC, RATE / 2, ACC, method), -50.0, abs_tol=1e-6)


def test_double_the_bits_gives_plus_100():
    assert math.isclose(bd_rate(RATE, ACC, RATE * 2, ACC), 100.0, abs_tol=1e-6)


def test_no_shared_accuracy_range_is_nan():
    assert math.isnan(bd_rate(RATE, ACC, RATE, ACC + 1.0))


def test_order_of_points_does_not_matter():
    shuffled = [3, 0, 4, 1, 2]
    assert math.isclose(bd_rate(RATE, ACC, RATE[shuffled] / 2, ACC[shuffled]), -50.0,
                        abs_tol=1e-6)


def test_coverage_reports_shared_range_and_saturation():
    capped = np.minimum(ACC, 0.2)                  # a codec that never passes 0.2
    c = coverage(ACC, capped)
    assert c["range"] == [0.10, 0.2]
    assert c["max_anchor"] == 0.33 and c["max_test"] == 0.2


def test_non_monotonic_point_is_dropped_and_reported():
    acc = ACC.copy()
    acc[3] = 0.20                                  # dips below the cheaper point
    r, q, dropped = monotone_points(RATE, acc)
    assert dropped == 1 and 0.4 not in r
    assert np.all(np.diff(q) > 0)
    with pytest.warns(UserWarning):
        bd_rate(RATE, ACC, RATE, acc)
