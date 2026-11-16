"""The rate weight: which latent cells get the discount, and what the loss and the log see.

A cell marked by mistake (a large box, a box off by one cell) would hand cheap bits to
the wrong place, and a weighted rate leaking into the log would fake the reported rate,
so each is checked on crops small enough to count cells by hand."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "train"))
from objective import objective, rate_bpp                           # noqa: E402
from rate_weight import cell_weights, weighted_rate                 # noqa: E402


def boxes(*rows):
    """collate()-style dict from (batch index, cx, cy, w, h) normalised rows."""
    t = torch.tensor(rows, dtype=torch.float32).view(-1, 5)
    return {"batch_idx": t[:, 0], "cls": torch.zeros(len(t)), "bboxes": t[:, 1:]}


def test_no_discount_is_all_ones():
    assert cell_weights(boxes((0, 0.5, 0.5, 0.1, 0.1)), 2, 64, 1.0).eq(1).all()


def test_tiny_box_marks_the_cells_it_touches_only():
    # 8x8 box centred in a 64 crop: pixels 28..36 -> cells 1 and 2 on both axes
    w = cell_weights(boxes((1, 0.5, 0.5, 8 / 64, 8 / 64)), 2, 64, 0.25)
    assert w.shape == (2, 1, 4, 4)
    assert w[1, 0, 1:3, 1:3].eq(0.25).all()
    assert w[1].eq(0.25).sum() == 4 and w[0].eq(1).all()        # other image untouched


def test_large_box_gets_no_discount():
    assert cell_weights(boxes((0, 0.5, 0.5, 0.75, 0.75)), 1, 64, 0.25).eq(1).all()


def fake_likelihoods():
    """y: 2 channels on 4x4 cells, z: 1 channel on 1x1; likelihood 0.5 = 1 bit each."""
    return {"y": torch.full((1, 2, 4, 4), 0.5), "z": torch.full((1, 1, 1, 1), 0.5)}


def test_weighted_rate_discounts_y_only():
    lk, n_pixels = fake_likelihoods(), 64 * 64
    ones = torch.ones(1, 1, 4, 4)
    assert weighted_rate(lk, ones, n_pixels) == pytest.approx(rate_bpp(lk, n_pixels).item())
    half = ones.clone()
    half[0, 0, 1:3, 1:3] = 0.5                       # 4 cells x 2 bits, half price
    assert weighted_rate(lk, half, n_pixels) == pytest.approx((32 - 4 + 1) / n_pixels)


def test_objective_logs_the_true_rate():
    x = torch.rand(1, 3, 64, 64)
    out = {"likelihoods": fake_likelihoods(), "x_hat": x}
    tiny = boxes((0, 0.5, 0.5, 8 / 64, 8 / 64))
    loss, parts = objective(out, x, tiny, lambda_d=0.0, terms=[], rho=0.5)
    assert parts["bpp"] == pytest.approx(33 / 4096)          # every bit, no discount
    assert parts["rate_w"] == pytest.approx(29 / 4096)       # what the loss saw
    assert loss.item() == pytest.approx(29 / 4096)
