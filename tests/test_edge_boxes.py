"""edge/boxes.py: margin growth, head band, and the keep map, on synthetic boxes only."""
import numpy as np
import pytest

from edge.boxes import expand, head_band, keep_map


def test_expand_grows_by_fraction_plus_pixels():
    # 100x200 box, 10 % + 5 px -> dx = 15, dy = 25
    assert expand((100, 100, 200, 300), 0.10, 5, 1000, 1000) == (85, 75, 215, 325)


def test_expand_is_clipped_to_the_frame():
    assert expand((0, 0, 50, 50), 0.5, 10, 60, 60) == (0, 0, 60, 60)


def test_head_band_is_top_thirty_percent():
    assert head_band((10, 100, 50, 300)) == pytest.approx((10, 100, 50, 160))


def test_keep_map_shape_rounds_up():
    assert keep_map([], 1024, 576, cell=8).shape == (72, 128)
    assert keep_map([], 850, 478, cell=8).shape == (60, 107)


def test_empty_frame_is_all_background():
    assert keep_map([], 64, 64, cell=8).max() == 0


def test_small_person_fully_kept_with_margin():
    # 16x32 box at (24, 16): margin 8 px -> (16, 8)-(48, 56) -> cells cols 2..5, rows 1..6
    k = keep_map([(24, 16, 40, 48)], 128, 128, cell=8, margin_frac=0, margin_px=8)
    assert k[1:7, 2:6].min() == 1.0
    assert k.sum() == 6 * 4                  # nothing outside the grown box


def test_large_person_body_halved_head_kept():
    # box height 96 of a 128 frame (>= 40 %): large
    k = keep_map([(32, 16, 64, 112)], 128, 128, cell=8, margin_frac=0, margin_px=0,
                 head_frac=0.25, large_frac=0.4, body_keep=0.5)
    head_rows = slice(2, 5)                  # y 16..40 -> rows 2..4
    body_rows = slice(5, 14)                 # y 40..112 -> rows 5..13
    assert k[head_rows, 4:8].min() == 1.0
    assert np.allclose(k[body_rows, 4:8], 0.5)
    assert k[:, :4].max() == 0 and k[:, 8:].max() == 0


def test_overlap_takes_maximum_so_a_head_is_never_lowered():
    big = (0, 0, 64, 120)                    # large: body 0.5
    small = (8, 40, 24, 56)                  # small person standing in front: 1.0
    k = keep_map([big, small], 128, 128, cell=8, margin_frac=0, margin_px=0)
    assert k[5:7, 1:3].min() == 1.0
    assert k.max() == 1.0 and k.min() == 0.0
