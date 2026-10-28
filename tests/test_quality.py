"""PSNR and MS-SSIM: identity, ordering, and the small-image guard.

The MS-SSIM test is skipped when torch / pytorch_msssim are not installed."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "codecs"))
from quality import MS_SSIM_MIN_SIDE, ms_ssim, psnr      # noqa: E402


def _image(h, w):
    rng = np.random.default_rng(1)
    base = np.linspace(0, 255, w, dtype=np.uint8)[None, :, None].repeat(h, 0)
    return np.clip(base.repeat(3, 2) + rng.integers(0, 30, (h, w, 3)), 0, 255
                   ).astype(np.uint8)


def test_psnr_identity_and_ordering():
    img = _image(64, 64)
    noisy = np.clip(img.astype(int) + 5, 0, 255).astype(np.uint8)
    noisier = np.clip(img.astype(int) + 20, 0, 255).astype(np.uint8)
    assert psnr(img, img) == float("inf")
    assert psnr(img, noisy) > psnr(img, noisier)
    with pytest.raises(ValueError):
        psnr(img, img[:32])


def test_ms_ssim_identity_ordering_and_size_guard():
    pytest.importorskip("pytorch_msssim")
    img = _image(200, 240)
    blurred = img.copy()
    blurred[:, 1:] = img[:, :-1]                    # a one-pixel shift: mild damage
    noisy = np.clip(img.astype(int) + np.random.default_rng(2).integers(-60, 60,
                    img.shape), 0, 255).astype(np.uint8)
    assert math.isclose(ms_ssim(img, img), 1.0, abs_tol=1e-6)
    assert ms_ssim(img, blurred) > ms_ssim(img, noisy)
    small = _image(MS_SSIM_MIN_SIDE - 1, 240)
    assert math.isnan(ms_ssim(small, small))
