"""The size-weighted loss: gamma = 0 must be Ultralytics' loss, and gamma must favour small.

Why the first test is the important one: gamma = 0 is the baseline of the ablation, so
if it drifted from the stock loss the claimed contribution would be measured against
something nobody else uses. Runs on a tiny random-weight detector, no download."""
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("ultralytics")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "train"))
from types import SimpleNamespace                            # noqa: E402

from size_weight import A0, size_weight                      # noqa: E402
from ultralytics.nn.tasks import DetectionModel              # noqa: E402
from weighted_loss import SizeWeightedLoss                   # noqa: E402


def test_weight_rules():
    areas = torch.tensor([4.0, 400.0, A0, 4 * A0])
    assert size_weight(areas, 0.0).tolist() == [1.0, 1.0, 1.0, 1.0]
    w = size_weight(areas, 1.0, w_max=8.0)
    assert w[0] == 8.0 and w[2] == 1.0 and w[3] == 0.25    # capped; a0 is the unit weight


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    model = DetectionModel("yolo11n.yaml", ch=3, nc=80, verbose=False).float()
    model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    model.train()
    preds = model(torch.rand(2, 3, 128, 128))
    batch = {"batch_idx": torch.tensor([0.0, 1.0]), "cls": torch.tensor([0.0, 2.0]),
             "bboxes": torch.tensor([[0.5, 0.5, 0.1, 0.1], [0.5, 0.5, 0.6, 0.6]])}
    return model, preds, batch


def test_gamma_zero_equals_the_stock_loss(setup):
    model, preds, batch = setup
    ours = SizeWeightedLoss(model, 0.0).forward_loss(preds, batch)
    stock = SizeWeightedLoss(model, 0.0)(preds, batch)[0].sum() / 2     # stock is x batch size
    assert ours.item() == pytest.approx(stock.item(), rel=1e-5)


def test_gamma_changes_the_loss_and_stays_differentiable(setup):
    model, preds, batch = setup
    a = SizeWeightedLoss(model, 0.0).forward_loss(preds, batch)
    b = SizeWeightedLoss(model, 1.0).forward_loss(preds, batch)
    assert a.item() != b.item() and b.requires_grad


def test_a_batch_without_objects_is_only_background(setup):
    # Common for crops; the assigner then returns a dummy index, which once crashed training.
    model, preds, _ = setup
    empty = {"batch_idx": torch.zeros(0), "cls": torch.zeros(0), "bboxes": torch.zeros(0, 4)}
    ours = SizeWeightedLoss(model, 1.0).forward_loss(preds, empty)
    stock = SizeWeightedLoss(model, 0.0)(preds, empty)[0].sum() / 2
    assert torch.isfinite(ours) and ours.item() == pytest.approx(stock.item(), rel=1e-5)
