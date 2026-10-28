"""Human-vision quality of a decoded frame: PSNR now, MS-SSIM when CompressAI is in.

Why record it at all in a machine-vision study: the claim "the task-aware codec saves X%
bits at equal AP" needs its price tag. Reviewers ask how much pixel fidelity was traded
away; a codec that keeps AP but drops PSNR by 6 dB is a different proposal from one
that keeps both. PSNR is computed on the RGB (BGR) 8-bit image, over all three
channels, which is the CompressAI / CLIC convention; YUV-PSNR, used by video codecs, is
not comparable and is not reported.
"""
import numpy as np


def psnr(reference, decoded):
    """Peak signal-to-noise ratio in dB between two uint8 images of equal shape."""
    if reference.shape != decoded.shape:
        raise ValueError(f"shape mismatch {reference.shape} vs {decoded.shape}")
    err = reference.astype(np.float64) - decoded.astype(np.float64)
    mse = float(np.mean(err * err))
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)
