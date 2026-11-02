"""The detector as a fixed differentiable function: gradients pass, weights never change.

Two details decide whether the detector is really frozen:
- eval() keeps batch-norm statistics fixed. In train mode they would drift towards
  compressed images, and the detector scoring the test set would no longer be the one
  named in the protocol.
- Only the Detect head is flagged as training, so that it returns the raw predictions
  the loss needs. That flag changes its output format, not its weights.
Input: RGB in [0, 1], the format Ultralytics feeds its model after preprocessing.
"""
from types import SimpleNamespace

from ultralytics import YOLO

from weighted_loss import SizeWeightedLoss

GAINS = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)      # Ultralytics' default loss gains


class FrozenDetector:
    def __init__(self, weights, gamma, device, w_max=8.0):
        self.model = YOLO(weights).model.to(device).float()
        self.model.args = GAINS                  # the checkpoint stores no usable gains
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self.model.model[-1].training = True     # raw outputs; see the module docstring
        self.loss = SizeWeightedLoss(self.model, gamma, w_max)

    def __call__(self, images, batch):
        """Size-weighted detection loss of `images` against the boxes in `batch`."""
        return self.loss.forward_loss(self.model(images), batch)

    def check_unchanged(self, before):
        """Stop a run whose detector moved: every result after that would be void."""
        state = self.model.state_dict()
        if any(not state[k].equal(v) for k, v in before.items()):
            raise RuntimeError("the frozen detector changed during training")

    def snapshot(self):
        """Copy of the weights and batch-norm statistics, for check_unchanged()."""
        return {k: v.clone() for k, v in self.model.state_dict().items()}
