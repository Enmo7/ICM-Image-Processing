"""Training glue for the auxiliary branch (aux_branch.py): catch y_hat, score it, warm up.

The branch reads the decoder's input. A forward pre-hook on the codec's decoder (g_s)
keeps the latest y_hat, so the codec's own code stays untouched and the branch sees
exactly what the decoder sees: noisy y in training, rounded y in validation.

Warm-up (our addition, not in the paper): the paper trains the codec and a branch from
scratch together for 80 epochs on all of COCO train2017. Our codec gets 6000 fine-tuning
steps, so an untrained branch would send noise into the encoder for most of them. The
branch therefore first trains alone on the frozen codec's latents (--aux-warmup steps);
the codec does not change during the warm-up, so its own training budget is the same as
in every other run. The branch is size-blind (gamma 0) and uses the same targets as the
main term (ground truth), as the paper's Eq. 5 uses one y for both terms.
"""
import json

import torch

from aux_branch import AuxBranch
from weighted_loss import SizeWeightedLoss


class AuxTerm:
    def __init__(self, codec, device, lr):
        self.y_hat = None
        codec.g_s.register_forward_pre_hook(self._catch)
        with torch.no_grad():                       # one pass to learn the latent's width
            codec(torch.zeros(1, 3, 64, 64, device=device))
        self.branch = AuxBranch(self.y_hat.shape[1]).to(device).train()
        self.loss = SizeWeightedLoss(self.branch, 0.0)
        self.opt = torch.optim.Adam(self.branch.parameters(), lr=lr)

    def _catch(self, module, inputs):
        self.y_hat = inputs[0]

    def __call__(self, x_hat, x, boxes):
        """The term for objective(): the branch's loss on the last forward pass's latent."""
        return self.loss.forward_loss(self.branch(self.y_hat), boxes)

    def step(self):
        """After loss.backward(): one clipped Adam step of the branch."""
        torch.nn.utils.clip_grad_norm_(self.branch.parameters(), 1.0)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)

    def warm_up(self, codec, loader, steps, device, log_path):
        """Train the branch alone on latents of the frozen codec; log every 500 steps."""
        step, recent = 0, []
        while step < steps:
            for x, boxes in loader:
                with torch.no_grad():
                    codec(x.to(device))
                loss = self.loss.forward_loss(self.branch(self.y_hat.detach()), boxes)
                loss.backward()
                self.step()
                step, recent = step + 1, recent + [loss.item()]
                if step % 500 == 0 or step == steps:
                    row = {"warmup_step": step, "aux": sum(recent) / len(recent)}
                    with open(log_path, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    print(row, flush=True)
                    recent = []
                if step == steps:
                    break
