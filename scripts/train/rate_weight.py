"""Rate weight: bits inside small boxes cost less in the loss, so the codec can spend more there.

    L = R_w + lambda_d * D + lambda_t * task,   R_w = sum over latents of rho(p) * bits(p)

rho(p) = rho (below 1) for a latent cell of y (16x16 pixels) that a tiny or small box
touches, and 1 elsewhere; the hyper-latent z is not weighted (one z cell spans 64x64
pixels, mostly background). The coded file is not changed: R_w is only what the loss
sees, and the log and every reported rate keep the true bits.

Why this and not the size weight: the bit measurement (RESULTS.md 2026-11-16) showed that
weighting the detection loss by object size does not move a single bit towards small
objects. This changes the price of those bits directly. Tiny and small boxes hold about
1% of the bits, so even a strong discount moves little of the total rate.

A box's size here is its visible area inside the crop, in original pixels (crops are at
scale 1), so a box cut by the crop edge counts by the part the codec sees.
"""
import math

import torch

STRIDE = 16             # pixels per latent cell of y, per side
SMALL = 32.0 ** 2       # tiny and small: COCO area below 32^2


def cell_weights(boxes, batch, size, rho):
    """batch x 1 x n x n weights for the y latents of `size` x `size` crops (n = size/16).

    boxes: the collate() dict, xywh normalised to the crop."""
    n = size // STRIDE
    w = torch.ones(batch, 1, n, n)
    if rho == 1.0:
        return w
    for b, (cx, cy, bw, bh) in zip(boxes["batch_idx"].tolist(), boxes["bboxes"].tolist()):
        if bw * bh * size * size >= SMALL:
            continue
        x0, x1 = (cx - bw / 2) * n, (cx + bw / 2) * n
        y0, y1 = (cy - bh / 2) * n, (cy + bh / 2) * n
        w[int(b), 0, max(int(math.floor(y0)), 0):int(math.ceil(y1)),
          max(int(math.floor(x0)), 0):int(math.ceil(x1))] = rho
    return w


def weighted_rate(likelihoods, weights, n_pixels):
    """Bits per pixel as the loss sees them: y bits times the cell weight, z bits as they are."""
    y = -torch.log2(likelihoods["y"]) * weights.to(likelihoods["y"].device)
    z = -torch.log2(likelihoods["z"])
    return (y.sum() + z.sum()) / n_pixels
