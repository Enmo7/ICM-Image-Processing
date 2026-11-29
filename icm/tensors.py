"""Image <-> tensor conversions of the learned codec, shared by evaluation and service.

One copy only: scripts/codecs/cheng_model.py (the numbers in RESULTS.md) and
icm/machine_codec.py (the production encoder/decoder) must pad, convert and round
exactly alike, or the deployed codec would not be the one that was measured.

Why padding: the analysis transform divides the size by 64, so an image is padded on
the right and bottom by repeating its edge, then cropped after decoding. The padded
pixels are coded, so their bits are counted over the ORIGINAL pixels, as for any codec.
"""
import numpy as np
import torch
import torch.nn.functional as F

STRIDE = 64                     # total downscale of the analysis transform


def pad(x):
    """Pad a 1x3xHxW tensor to multiples of STRIDE (right and bottom, edge repeated)."""
    h, w = x.shape[2:]
    return F.pad(x, (0, -w % STRIDE, 0, -h % STRIDE), mode="replicate")


def to_tensor(bgr):
    """uint8 BGR HxWx3 -> float RGB 1x3xHxW in [0, 1], the model's input."""
    return torch.from_numpy(bgr[:, :, ::-1].copy()).permute(2, 0, 1)[None].float() / 255


def to_image(x):
    """float RGB 1x3xHxW -> uint8 BGR HxWx3, rounded as an 8-bit decoder output would be."""
    rgb = x[0].clamp(0, 1).permute(1, 2, 0).numpy()
    return (rgb[:, :, ::-1] * 255).round().astype(np.uint8)
