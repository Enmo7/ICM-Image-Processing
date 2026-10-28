"""The JPEG codec script: round trip, bitrate bookkeeping, header/payload split."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "codecs"))
from common import bits_per_pixel          # noqa: E402  (scripts/codecs on the path)
from jpeg import code_one                  # noqa: E402
from jpeg_bytes import split_jpeg          # noqa: E402
from quality import psnr                   # noqa: E402

ROW = {"width": 256, "height": 128}


def _image():
    rng = np.random.default_rng(0)
    smooth = np.linspace(0, 255, 256, dtype=np.uint8)[None, :, None].repeat(128, 0)
    return np.clip(smooth.repeat(3, 2) + rng.integers(0, 20, (128, 256, 3)), 0, 255
                   ).astype(np.uint8)


def test_round_trip_keeps_the_original_size_even_when_downscaled():
    img = _image()
    for scale in (1.0, 0.5, 0.25):
        dec, buf, enc_s, dec_s = code_one(img, 50, scale, "lanczos", "lanczos")
        assert dec.shape == img.shape and len(buf) > 0 and enc_s >= 0 and dec_s >= 0


def test_bits_per_pixel_uses_the_original_pixel_count():
    _, full, _, _ = code_one(_image(), 50, 1.0)
    _, half, _, _ = code_one(_image(), 50, 0.5)
    assert len(half) < len(full)                                 # fewer bytes...
    assert bits_per_pixel(len(half), ROW) == len(half) * 8 / (256 * 128)   # ...same divisor


def test_header_and_payload_sum_to_the_file_and_header_is_fixed_cost():
    _, buf_lo, _, _ = code_one(_image(), 10, 1.0)
    _, buf_hi, _, _ = code_one(_image(), 90, 1.0)
    for buf in (buf_lo, buf_hi):
        header, payload = split_jpeg(buf)
        assert header + payload == len(buf) and payload > 0
    h_lo, p_lo = split_jpeg(buf_lo)
    h_hi, p_hi = split_jpeg(buf_hi)
    assert abs(h_lo - h_hi) < 200 < p_hi - p_lo          # headers alike, payload grows


def test_higher_quality_gives_higher_psnr_and_444_beats_420():
    img = _image()
    dec10, _, _, _ = code_one(img, 10, 1.0)
    dec90, _, _, _ = code_one(img, 90, 1.0)
    dec90_444, _, _, _ = code_one(img, 90, 1.0, chroma="444")
    assert psnr(img, dec10) < psnr(img, dec90) < psnr(img, dec90_444)
    assert psnr(img, img) == float("inf")
