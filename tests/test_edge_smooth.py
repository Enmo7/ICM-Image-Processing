"""edge/smooth.py on the CPU with a synthetic noise image: kept cells stay exact,
background cells lose their texture. (The live pipeline runs the same code on CUDA.)"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from edge.smooth import Smoother  # noqa: E402


@pytest.fixture
def noise():
    return np.random.default_rng(0).integers(0, 256, (64, 96, 3), dtype=np.uint8)


def test_all_kept_is_returned_untouched(noise):
    out = Smoother(96, 64, down=8, device="cpu")(noise, np.ones((8, 12), np.float32))
    assert out is noise


def test_background_is_smoothed_and_kept_area_is_exact(noise):
    keep = np.zeros((8, 12), np.float32)
    keep[2:6, 3:9] = 1.0                       # pixels y 16..48, x 24..72
    out = Smoother(96, 64, down=8, device="cpu")(noise, keep)
    assert out.shape == noise.shape and out.dtype == np.uint8
    # well inside the kept block (away from the bilinear edge) the frame is unchanged
    assert np.abs(out[24:40, 36:60].astype(int) - noise[24:40, 36:60]).max() <= 1
    # background texture is gone: far lower variation than the noise had
    assert out[:, :8].std() < 0.25 * noise[:, :8].std()
