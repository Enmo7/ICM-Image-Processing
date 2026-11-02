"""Padding and one real round trip of cheng2020-attn, on an untrained model.

The size checks matter: a decoded image one pixel off would crash the detector run much
later, and a padded image left uncropped would shift every box. Skipped without CompressAI."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("compressai")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "codecs"))
from cheng_model import HEADER_BYTES, STRIDE, code_one, pad, to_image, to_tensor  # noqa: E402


@pytest.mark.parametrize("h,w", [(64, 64), (65, 127), (375, 500)])
def test_pad_reaches_a_multiple_and_never_shrinks(h, w):
    out = pad(to_tensor(np.zeros((h, w, 3), np.uint8)))
    assert out.shape[2] % STRIDE == 0 and out.shape[3] % STRIDE == 0
    assert h <= out.shape[2] < h + STRIDE and w <= out.shape[3] < w + STRIDE


def test_tensor_round_trip_keeps_pixels_and_channel_order():
    img = np.random.default_rng(0).integers(0, 256, (8, 9, 3), np.uint8)
    assert np.array_equal(to_image(to_tensor(img)), img)


def test_round_trip_counts_bytes_and_crops_to_the_original_size():
    from compressai.zoo import cheng2020_attn
    model = cheng2020_attn(quality=1, pretrained=False).eval()
    model.update(force=True)
    img = np.random.default_rng(0).integers(0, 256, (70, 90, 3), np.uint8)
    dec, total, payload, enc_s, dec_s = code_one(model, img)
    assert dec.shape == img.shape and dec.dtype == np.uint8
    assert total == payload + HEADER_BYTES and payload > 0
    assert enc_s > 0 and dec_s > 0
