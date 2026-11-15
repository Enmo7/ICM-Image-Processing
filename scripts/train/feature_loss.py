"""Second form of the size weight: a weighted distance in the frozen detector's features.

The detection loss (weighted_loss.py) reaches an object only through the assigner and
the detector's current predictions, and gamma = 1 did not help with it (RESULTS.md,
2026-11-03), although 92% of tiny boxes do get an anchor (assigned_share.py). This term
does not depend on predictions: it asks the codec to keep the detector's stride-8
features, the level that carries small objects, close to those of the original image,
with each cell weighted by the w(a) of the boxes covering it.

    F = sum(W * mean_c (f(x_hat) - f(x))^2) / sum(W)

W is 1 outside boxes and the largest w(a) of the boxes over a cell. Dividing by sum(W)
keeps the scale of F the same for every gamma, so one lambda_f serves the ablation, and
gamma = 0 is a plain feature distance: the control. Boxes live only in training; at test
time the codec sees an image and nothing else.
"""
import torch

from size_weight import size_weight

P3_LAYER = 16       # YOLO11m: the stride-8 neck output the Detect head reads (head.f[0])


class FeatureLoss:
    def __init__(self, model, gamma, w_max=8.0, layer=P3_LAYER):
        self.model, self.gamma, self.w_max = model, gamma, w_max
        self.stored = {}
        model.model[layer].register_forward_hook(
            lambda _m, _i, out: self.stored.__setitem__("f", out))

    def features(self, images):
        self.model(images)
        return self.stored["f"]

    def weight_map(self, batch, shape, crop):
        """(B, 1, h, w): w(a) of the boxes over each cell, 1 elsewhere."""
        n, _, h, w = shape
        out = torch.ones(n, 1, h, w, device=batch["bboxes"].device)
        for i, (cx, cy, bw, bh) in zip(batch["batch_idx"].long().tolist(),
                                       batch["bboxes"].tolist()):
            weight = size_weight(torch.tensor(bw * bh * crop * crop), self.gamma,
                                 self.w_max).item()
            x0, x1 = int((cx - bw / 2) * w), max(int((cx - bw / 2) * w) + 1, round((cx + bw / 2) * w))
            y0, y1 = int((cy - bh / 2) * h), max(int((cy - bh / 2) * h) + 1, round((cy + bh / 2) * h))
            cell = out[i, 0, y0:y1, x0:x1]
            cell.copy_(cell.clamp(min=weight))
        return out

    def __call__(self, x_hat, x, batch):
        with torch.no_grad():
            target = self.features(x).detach()
        f = self.features(x_hat)
        dist = (f - target).pow(2).mean(1, keepdim=True)
        weights = self.weight_map(batch, f.shape, x.shape[-1]).to(f.device)
        return (weights * dist).sum() / weights.sum()
