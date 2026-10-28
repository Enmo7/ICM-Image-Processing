"""Human-vision quality of a decoded frame: PSNR and MS-SSIM against the reference.

Why record it at all in a machine-vision study: the claim "the task-aware codec saves X%
bits at equal AP" needs its price tag. Reviewers ask how much pixel fidelity was traded
away; a codec that keeps AP but drops PSNR by 6 dB is a different proposal from one
that keeps both.

- PSNR is computed on the RGB (BGR) 8-bit image, over all three channels, which is the
  CompressAI / CLIC convention; YUV-PSNR, used by video codecs, is not comparable and
  is not reported.
- MS-SSIM (Wang et al. 2003) uses pytorch_msssim with the standard 5-scale weights, on
  RGB in [0, 255]. The 5 scales need both sides above 176 px; smaller images get NaN
  rather than a number computed with fewer scales, which would not be comparable.
"""
import numpy as np

MS_SSIM_MIN_SIDE = 176          # (11 - 1) * 2 ** 4 + 1 for the standard 5 scales


def psnr(reference, decoded):
    """Peak signal-to-noise ratio in dB between two uint8 images of equal shape."""
    if reference.shape != decoded.shape:
        raise ValueError(f"shape mismatch {reference.shape} vs {decoded.shape}")
    err = reference.astype(np.float64) - decoded.astype(np.float64)
    mse = float(np.mean(err * err))
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


def _torch():
    """torch with a device chosen once: GPU if present (ms per frame), else a CPU with
    few threads. Several codec scripts run side by side, and torch's default of one
    thread per core made three of them fight over the CPU (x265 slowed 10x)."""
    import torch                                   # imported here: tests need no torch
    if not hasattr(_torch, "device"):
        torch.set_num_threads(4)
        _torch.device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch, _torch.device


def ms_ssim(reference, decoded):
    """Multi-scale SSIM in [0, 1] between two uint8 BGR images; NaN if too small."""
    from pytorch_msssim import ms_ssim as _ms_ssim
    if reference.shape != decoded.shape:
        raise ValueError(f"shape mismatch {reference.shape} vs {decoded.shape}")
    if min(reference.shape[:2]) < MS_SSIM_MIN_SIDE:
        return float("nan")
    torch, device = _torch()
    to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a[:, :, ::-1])).permute(
        2, 0, 1)[None].float().to(device)          # BGR -> RGB, 1x3xHxW
    with torch.no_grad():
        return float(_ms_ssim(to_t(reference), to_t(decoded), data_range=255))
