"""The size-weighted feature distance: zero on identical images, weights where the boxes are.

Runs on a tiny random-weight detector, no download. The weight map is the part that can
silently go wrong (a box shifted by a cell, or the weight of a large box spilling over a
small one), so it is checked cell by cell."""
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("ultralytics")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "train"))
from feature_loss import FeatureLoss                         # noqa: E402
from ultralytics.nn.tasks import DetectionModel              # noqa: E402

CROP = 64       # 8 x 8 cells at stride 8


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = DetectionModel("yolo11n.yaml", ch=3, nc=80, verbose=False).float().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def one_box(cx, cy, w, h):
    return {"batch_idx": torch.tensor([0.0]), "cls": torch.tensor([0.0]),
            "bboxes": torch.tensor([[cx, cy, w, h]])}


def test_weight_map_marks_only_the_box_cells(model):
    box = one_box(0.25, 0.25, 0.25, 0.25)           # 16 x 16 pixels: cells 1..2
    w = FeatureLoss(model, 1.0).weight_map(box, (1, 1, 8, 8), CROP)
    assert w[0, 0, 1:3, 1:3].eq(8.0).all()          # tiny box: capped weight
    assert w.sum().item() == 64 - 4 + 4 * 8.0
    assert FeatureLoss(model, 0.0).weight_map(box, (1, 1, 8, 8), CROP).eq(1.0).all()


def test_a_small_box_inside_a_large_one_keeps_its_weight(model):
    both = {"batch_idx": torch.tensor([0.0, 0.0]), "cls": torch.tensor([0.0, 0.0]),
            "bboxes": torch.tensor([[0.5, 0.5, 1.0, 1.0], [0.25, 0.25, 0.25, 0.25]])}
    w = FeatureLoss(model, 1.0).weight_map(both, (1, 1, 8, 8), CROP)
    # The crop-sized box is 64 x 64 pixels, below a0 = 96^2: weight (96 / 64)^2 = 2.25.
    assert w[0, 0, 1, 1].item() == 8.0 and w[0, 0, 6, 6].item() == pytest.approx(2.25)


def test_zero_on_identical_images_and_differentiable(model):
    x = torch.rand(1, 3, CROP, CROP)
    loss = FeatureLoss(model, 1.0)
    assert loss(x, x, one_box(0.5, 0.5, 0.2, 0.2)).item() == 0.0
    x_hat = (x + 0.1 * torch.randn_like(x)).requires_grad_(True)
    value = loss(x_hat, x, one_box(0.5, 0.5, 0.2, 0.2))
    value.backward()
    assert value.item() > 0 and x_hat.grad.abs().sum() > 0
