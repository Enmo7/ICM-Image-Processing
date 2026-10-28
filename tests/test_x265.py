"""The x265 codec script: round trip through ffmpeg, odd sizes, NAL split, QP ordering.

Skipped when imageio-ffmpeg (the bundled ffmpeg binary) is not installed."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("imageio_ffmpeg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "codecs"))
from hevc_bytes import split_hevc          # noqa: E402
from quality import psnr                   # noqa: E402
from x265 import code_one                  # noqa: E402


def _image(h=96, w=128):
    rng = np.random.default_rng(0)
    smooth = np.linspace(0, 255, w, dtype=np.uint8)[None, :, None].repeat(h, 0)
    return np.clip(smooth.repeat(3, 2) + rng.integers(0, 20, (h, w, 3)), 0, 255
                   ).astype(np.uint8)


def test_round_trip_keeps_shape_and_more_bits_give_higher_psnr():
    img = _image()
    dec_hi, bits_hi, enc_s, dec_s = code_one(img, "qp=22")
    dec_lo, bits_lo, _, _ = code_one(img, "qp=47")
    assert dec_hi.shape == img.shape and enc_s > 0 and dec_s > 0
    assert len(bits_hi) > len(bits_lo)
    assert psnr(img, dec_hi) > psnr(img, dec_lo)


def test_odd_sizes_work_in_both_chroma_formats():
    img = _image(95, 127)
    for chroma in ("420", "444"):
        dec, bits, _, _ = code_one(img, "qp=32", chroma)
        assert dec.shape == img.shape and len(bits) > 0


def test_downscaled_round_trip_returns_the_original_size():
    img = _image()
    dec, bits, _, _ = code_one(img, "qp=32", scale=0.5, down="lanczos", up="lanczos")
    assert dec.shape == img.shape


def test_nal_split_sums_to_the_stream_and_finds_parameter_sets():
    _, bits, _, _ = code_one(_image(), "qp=32")
    header, payload = split_hevc(bits)
    assert header + payload == len(bits)
    assert 0 < header < 200 and payload > 0    # VPS+SPS+PPS only: info=0 drops the SEI
