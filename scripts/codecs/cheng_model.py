"""cheng2020-attn from CompressAI: loading one quality level and one real round trip.

Bits here are real: compress() runs the entropy coder and the size is the length of the
strings, never an estimate from the likelihoods. The estimate runs 0.3-4% low on COCO
images, which would flatter this codec against JPEG and x265.

Why the CPU: the autoregressive context model codes one latent at a time, so the GPU
gains nothing, and CompressAI warns that entropy coding across devices can break. One
core takes 14-19 s per 640x480 image; cheng2020.py runs many cores side by side.

Why padding: the analysis transform divides the size by 64, so an image is padded on
the right and bottom by repeating its edge, then cropped after decoding. The padded
pixels are coded, so their bits are counted over the ORIGINAL pixels, as for any codec.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F
from compressai.zoo import cheng2020_attn

STRIDE = 64                     # total downscale of the analysis transform
HEADER_BYTES = 8                # height, width (2 bytes each), length of the first string


def load_codec(quality, checkpoint=None):
    """The MSE pre-trained model of `quality` (1-6), or the same model from a checkpoint."""
    model = cheng2020_attn(quality=quality, metric="mse", pretrained=checkpoint is None)
    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    model.update(force=True)    # builds the CDF tables the entropy coder needs
    return model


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


def code_one(model, bgr):
    """(decoded BGR image, coded bytes including header, payload bytes, encode s, decode s)."""
    h, w = bgr.shape[:2]
    with torch.no_grad():
        t0 = time.perf_counter()
        coded = model.compress(pad(to_tensor(bgr)))
        t1 = time.perf_counter()
        out = model.decompress(coded["strings"], coded["shape"])
        t2 = time.perf_counter()
    payload = sum(len(s) for part in coded["strings"] for s in part)
    dec = to_image(out["x_hat"][:, :, :h, :w])
    return dec, payload + HEADER_BYTES, payload, t1 - t0, t2 - t1
