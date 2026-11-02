"""The contribution in one line: w(a) = min(w_max, (a0 / a) ** gamma).

An object of area `a` pushes on the codec with weight w(a). gamma = 0 gives w = 1 for
every object: the size-blind loss of earlier work, so one parameter defines the method
and gives its ablation. a0 = 96^2 is where COCO's "large" begins, so large objects keep
a weight of at most 1 and only smaller ones are boosted. w_max stops a 2-pixel box from
taking over a batch: its label is the least reliable one in the set.
"""
import torch

A0 = 96.0 ** 2


def size_weight(area, gamma, w_max=8.0, a0=A0):
    """Weight per object, from box areas in original pixels (a tensor of any shape)."""
    return torch.minimum((a0 / area.clamp(min=1.0)) ** gamma,
                         torch.as_tensor(w_max, dtype=area.dtype, device=area.device))
