"""edge/smooth420.py and the pipe helpers of edge/streamio.py, on the CPU with
synthetic arrays: the I420 smoother keeps kept areas exact, smooths the background, and
matches smoothing in BGR (the operations are linear, so they commute with the colour
transform); exact reads survive short reads."""
import io

import numpy as np
import pytest

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
from edge.smooth import Smoother  # noqa: E402
from edge.smooth420 import Smoother420, to_bgr  # noqa: E402
from edge.streamio import frame_shape, read_exact  # noqa: E402


@pytest.fixture
def bgr():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)


def test_all_kept_is_untouched_and_kept_area_is_exact(bgr):
    i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    sm = Smoother420(96, 64, down=8, device="cpu")
    assert sm(i420, np.ones((8, 12), np.float32)) is i420
    keep = np.zeros((8, 12), np.float32)
    keep[2:6, 3:9] = 1.0                                   # pixels y 16..48, x 24..72
    out = sm(i420, keep)
    assert out.shape == i420.shape == frame_shape("yuv420p", 96, 64)
    assert np.abs(out[24:40, 36:60].astype(int) - i420[24:40, 36:60]).max() <= 1   # Y
    assert out[:64, :8].std() < 0.25 * i420[:64, :8].std()  # background Y smoothed


def test_same_picture_as_smoothing_in_bgr(bgr):
    keep = np.zeros((8, 12), np.float32)
    keep[1:4, 2:7] = 1.0
    a = Smoother(96, 64, down=8, device="cpu")(bgr, keep)
    a = cv2.cvtColor(a, cv2.COLOR_BGR2YUV_I420).astype(int)
    b = Smoother420(96, 64, down=8, device="cpu")(cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420),
                                                  keep).astype(int)
    # Y is identical up to rounding away from the keep edge; chroma within a few levels
    # (the BGR path subsamples chroma AFTER blending, this one before)
    assert np.median(np.abs(a[:64] - b[:64])) <= 1
    assert np.mean(np.abs(a - b)) < 3
    assert to_bgr(b.astype(np.uint8)).shape == bgr.shape


def test_odd_sizes_are_refused():
    with pytest.raises(ValueError):
        Smoother420(95, 64, device="cpu")


def test_read_exact_handles_short_reads_and_eof():
    class Slow(io.BytesIO):
        def readinto(self, mv):                            # at most 3 bytes per call
            return super().readinto(mv[:3])
    f = Slow(bytes(range(10)))
    assert bytes(read_exact(f, 4)) == bytes(range(4))
    assert bytes(read_exact(f, 4)) == bytes(range(4, 8))
    assert read_exact(f, 4) is None                        # only 2 bytes left: EOF
