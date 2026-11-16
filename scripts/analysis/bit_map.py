"""Where a learned codec spends its bits: a bit map per pixel, and which object owns each pixel.

The bits are the model's own estimate, -log2 of the likelihood of every quantised latent,
from one forward pass (no entropy coder). The estimate runs 0.3-4% below the real coded
size (cheng_model.py), which does not matter for shares: every region is estimated the
same way.

Resolution: cheng2020 has one latent position y per 16x16 pixels and one hyper-latent z
per 64x64. The bits of a position are spread evenly over its pixels, so a tiny box (under
16x16) is measured with the cells around it. A tiny box that gets more bits shows up as a
denser cell, but the map cannot say which pixel inside the cell got them.

Regions: a pixel inside several boxes belongs to the smallest one (tiny wins over large),
because the question is whether small objects get bits. Crowd boxes are not objects in
COCO's sense and stay background. Padding added to reach a multiple of 64 is coded too;
its bits are kept as their own "padding" region, so all regions add up to the full rate.
"""
import math

import numpy as np
import torch

from icm.sizes import size_label

REGIONS = ("background", "tiny", "small", "medium", "large")
STRIDES = {"y": 16, "z": 64}        # pixels per latent position, per side


def latent_bits(likelihoods):
    """1x1xhxw bits per latent position: -log2 likelihood summed over channels."""
    return (-torch.log2(likelihoods.clamp_min(1e-9))).sum(1, keepdim=True)


@torch.no_grad()
def bit_map(model, x, h, w):
    """(HxW bits per pixel inside the image, total bits including padding).

    x is the padded 1x3xHxW input; h, w the original size."""
    likelihoods = model(x)["likelihoods"]
    out = torch.zeros(1, 1, *x.shape[2:], device=x.device, dtype=torch.float64)
    for key, s in STRIDES.items():
        b = latent_bits(likelihoods[key]).double() / s ** 2
        assert b.shape[2] * s == x.shape[2] and b.shape[3] * s == x.shape[3], key
        out += b.repeat_interleave(s, 2).repeat_interleave(s, 3)
    return out[0, 0, :h, :w].cpu().numpy(), float(out.sum())


def label_map(anns, h, w):
    """HxW int8: index into REGIONS; smaller boxes are painted last so they win."""
    lab = np.zeros((h, w), np.int8)
    boxes = [a for a in anns if not a.get("iscrowd")]
    for a in sorted(boxes, key=lambda a: -a["bbox"][2] * a["bbox"][3]):
        x, y, bw, bh = a["bbox"]
        x0, y0 = max(int(math.floor(x)), 0), max(int(math.floor(y)), 0)
        x1, y1 = int(math.ceil(x + bw)), int(math.ceil(y + bh))
        lab[y0:y1, x0:x1] = REGIONS.index(size_label(bw * bh))
    return lab


def region_sums(bits, lab, total):
    """{region: [bits, pixels]} for one image, plus "padding": [bits outside it, 0]."""
    b = np.bincount(lab.ravel(), weights=bits.ravel(), minlength=len(REGIONS))
    n = np.bincount(lab.ravel(), minlength=len(REGIONS))
    out = {r: [float(b[i]), int(n[i])] for i, r in enumerate(REGIONS)}
    out["padding"] = [total - float(b.sum()), 0]
    return out
