"""Readiness: one golden round trip at start, before the service says it can code.

/healthz says the process is alive; /readyz says it can actually code. The difference
matters behind a load balancer: weights that fail their SHA256SUMS check, a missing
file key or a decoder that is not deterministic on this CPU all leave the process
alive but useless, and traffic must not be sent to it.

The golden check: encode a fixed synthetic image (gradients and two flat blocks, no
private data) at level 1 with the serving model, decode it TWICE, and require
  - both decodes bit-identical (a valid stream must decode the same every time; the
    forged-file defect showed this decoder can otherwise return varying images), and
  - PSNR >= PSNR_FLOOR. Measured on this image at level 1: 32.6 dB (MSE model) and
    31.2 dB (fine-tuned g00); 25 dB leaves room for CPU differences yet a decoder
    producing garbage scores far below it.
"""
import numpy as np

PSNR_FLOOR = 25.0


def golden_image():
    """128x128 BGR: smooth gradients plus two flat blocks (small object stand-ins)."""
    yy, xx = np.mgrid[0:128, 0:128]
    img = np.stack([xx * 2, yy * 2, xx + yy], -1).astype(np.uint8)
    img[40:60, 30:70] = (20, 200, 240)
    img[90:100, 80:90] = (250, 30, 30)
    return img


def self_test(codec) -> str | None:
    """None if the codec passes the golden round trip, else the reason it does not."""
    img = golden_image()
    data = codec.encode(img, 1)
    first, second = codec.decode(data), codec.decode(data)
    if not np.array_equal(first, second):
        return "decoder is not deterministic"
    mse = float(((first.astype(np.float64) - img) ** 2).mean())
    psnr = 10 * np.log10(255 ** 2 / max(mse, 1e-12))
    if psnr < PSNR_FLOOR:
        return f"golden PSNR {psnr:.1f} dB below {PSNR_FLOOR} dB"
    return None


class Readiness:
    """'pending' until the self test ends, then 'ready' or 'failed: <reason>'."""

    def __init__(self):
        self.state = "pending"

    def run(self, codec):
        try:
            reason = self_test(codec)
        except Exception as e:                # any failure means "not ready", not a crash
            reason = f"{type(e).__name__}: {e}"
        self.state = "ready" if reason is None else f"failed: {reason}"
