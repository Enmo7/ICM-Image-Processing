"""The auxiliary branch (Iino et al.): shapes, gradient into the latent, hook, warm-up.

The branch only helps if its loss reaches the encoder through y_hat, and the warm-up is
only fair if the codec does not move during it, so both are checked here on CPU with a
small untrained cheng2020 and 64x64 crops."""
import sys
from pathlib import Path

import torch
from compressai.zoo import cheng2020_attn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "train"))
from aux_branch import AuxBranch                     # noqa: E402
from aux_training import AuxTerm                     # noqa: E402
from weighted_loss import SizeWeightedLoss           # noqa: E402


def boxes():
    """One 8x8 and one 20x20 box in image 0 of a batch, normalised xywh."""
    return {"batch_idx": torch.tensor([0.0, 0.0]), "cls": torch.tensor([0.0, 2.0]),
            "bboxes": torch.tensor([[0.3, 0.3, 0.125, 0.125], [0.6, 0.6, 0.3, 0.3]])}


def test_branch_outputs_three_levels_at_strides_8_16_32():
    preds = AuxBranch(128)(torch.randn(2, 128, 16, 16))          # a 256 crop's latent
    assert [tuple(f.shape[2:]) for f in preds["feats"]] == [(32, 32), (16, 16), (8, 8)]


def test_aux_loss_reaches_the_latent():
    branch = AuxBranch(128)
    y_hat = torch.randn(1, 128, 4, 4, requires_grad=True)       # a 64 crop's latent
    loss = SizeWeightedLoss(branch, 0.0).forward_loss(branch(y_hat), boxes())
    loss.backward()
    assert torch.isfinite(loss) and y_hat.grad.abs().sum() > 0


def small_codec():
    torch.manual_seed(0)
    return cheng2020_attn(quality=1, pretrained=False).train()


def test_hook_catches_the_decoder_input():
    codec = small_codec()
    term = AuxTerm(codec, "cpu", 1e-4)
    out = codec(torch.rand(1, 3, 64, 64))
    assert term.y_hat.shape == (1, 128, 4, 4)
    assert torch.allclose(codec.g_s(term.y_hat), out["x_hat"])  # exactly what g_s decoded


def test_warm_up_trains_the_branch_and_leaves_the_codec(tmp_path):
    codec = small_codec()
    term = AuxTerm(codec, "cpu", 1e-3)
    before_codec = {k: v.clone() for k, v in codec.state_dict().items()}
    before_branch = {k: v.clone() for k, v in term.branch.state_dict().items()}
    loader = [(torch.rand(1, 3, 64, 64), boxes())] * 2
    term.warm_up(codec, loader, 2, "cpu", tmp_path / "warmup.jsonl")
    assert all(codec.state_dict()[k].equal(v) for k, v in before_codec.items())
    assert any(not term.branch.state_dict()[k].equal(v) for k, v in before_branch.items())
    assert (tmp_path / "warmup.jsonl").read_text().count("\n") == 1
