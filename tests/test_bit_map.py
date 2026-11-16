"""The bit map behind "where the bits go": bits spread over pixels, regions, and their sums.

A wrong spread or a lost padding bit would move bits between regions and fake the
answer, so each rule is checked on a fake model with likelihoods known by hand."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
from bit_map import REGIONS, bit_map, label_map, region_sums      # noqa: E402
from bits_table import density, extra_share                       # noqa: E402


def box(x, y, w, h, crowd=0):
    return {"bbox": [x, y, w, h], "iscrowd": crowd}


class FakeCodec:
    """y: 4 channels at stride 16, z: 2 channels at stride 64; likelihood 0.5 = 1 bit each."""

    def __call__(self, x):
        h, w = x.shape[2:]
        return {"likelihoods": {"y": torch.full((1, 4, h // 16, w // 16), 0.5),
                                "z": torch.full((1, 2, h // 64, w // 64), 0.5)}}


def test_bit_map_spreads_every_bit_and_keeps_padding():
    bits, total = bit_map(FakeCodec(), torch.zeros(1, 3, 64, 128), 50, 100)
    # 4 bits per 16x16 cell + 2 bits per 64x64 cell, spread evenly over the pixels
    assert bits.shape == (50, 100)
    assert bits[0, 0] == pytest.approx(4 / 256 + 2 / 4096)
    assert total == pytest.approx(4 * 4 * 8 + 2 * 1 * 2)        # padded image, all bits


def test_label_map_smaller_box_wins_and_crowd_is_background():
    lab = label_map([box(0, 0, 100, 100), box(10, 10, 8, 8), box(50, 50, 20, 20, crowd=1)],
                    120, 120)
    assert REGIONS[lab[12, 12]] == "tiny"          # inside both: the tiny box wins
    assert REGIONS[lab[90, 90]] == "large"
    assert REGIONS[lab[110, 110]] == "background"
    assert REGIONS[lab[60, 105]] == "background"   # crowd only, outside the large box


def test_label_map_rounds_out_and_clips_at_the_border():
    lab = label_map([box(-2.5, 3.2, 10.0, 4.0)], 20, 20)
    assert lab[3:8, 0:8].all() and not lab[8:, :].any() and not lab[:3, :].any()


def test_region_sums_add_up_to_the_total():
    bits = np.ones((10, 10))
    lab = np.zeros((10, 10), np.int8)
    lab[:2, :5] = REGIONS.index("small")
    sums = region_sums(bits, lab, total=130.0)
    assert sums["small"] == [10.0, 10] and sums["background"] == [90.0, 90]
    assert sums["padding"] == [30.0, 0]
    assert sum(v[0] for v in sums.values()) == pytest.approx(130.0)


def test_density_and_extra_share():
    # one image, columns background, tiny, small, medium, large, padding
    pixels = np.array([[80, 10, 10, 0, 0, 0]])
    bits = np.array([[40.0, 20.0, 10.0, 0, 0, 0]])         # image 0.7 bpp, tiny 2.0 bpp
    assert density(bits, pixels)[1] == pytest.approx(2.0 / 0.7)
    more = bits + np.array([[0.0, 30.0, 10.0, 0, 0, 0]])   # 40 extra bits, 30 to tiny
    assert extra_share(bits, more)[1] == pytest.approx(75.0)
