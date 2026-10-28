"""JPEG baseline (OpenCV / libjpeg), optionally after downscaling.

    python scripts/codecs/jpeg.py --manifest data/real/manifest.json --results results/real
        --qualities 10 20 30 50 70 90 [--scale 0.5 --down lanczos --up lanczos]
        [--chroma 444]

Why JPEG first: it needs no external encoder, runs in seconds, and its blocking
artefacts at low quality are the classic way small objects vanish. It is the weakest
anchor; x265 (HEVC) is the main classical anchor.

Everything that changes the bits or the pixels is a CLI flag AND part of the codec name:
  --scale      downscale before coding, upscale after (Le et al. baseline); see resize.py
  --down/--up  the two resampling filters
  --chroma     420 (libjpeg default, halves the colour resolution: a hidden downscale of
               the chroma planes) or 444 (full colour resolution)
Per image the script stores bpp (whole file), bpp_payload (without tables/markers),
PSNR against the reference, and encode/decode seconds (see common.py).
"""
import argparse
import time

import cv2

from common import (bits_per_pixel, load_manifest, read_frame, save_setting,
                    write_decoded)
from jpeg_bytes import split_jpeg
from quality import ms_ssim, psnr
from resize import downscale, scale_suffix, upscale

CHROMA = {"420": cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420,
          "444": cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444}


def code_one(img, quality, scale=1.0, down="area", up="linear", chroma="420"):
    """(decoded image at original size, coded bytes, encode s, decode s)."""
    h, w = img.shape[:2]
    small = downscale(img, scale, down)
    flags = [cv2.IMWRITE_JPEG_QUALITY, quality,
             cv2.IMWRITE_JPEG_SAMPLING_FACTOR, CHROMA[chroma]]
    t0 = time.perf_counter()
    ok, buf = cv2.imencode(".jpg", small, flags)
    t1 = time.perf_counter()
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    t2 = time.perf_counter()
    return upscale(dec, w, h, up), buf.tobytes(), t1 - t0, t2 - t1


def codec_name(a):
    """"jpeg" plus suffixes for every non-default choice, e.g. jpeg_s50-lanczos_444."""
    return "jpeg" + scale_suffix(a.scale, a.down, a.up) + ("_444" if a.chroma == "444"
                                                            else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--results", required=True, help="e.g. results/real")
    ap.add_argument("--qualities", type=int, nargs="+", default=[10, 20, 30, 50, 70, 90])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--down", default="area", choices=["area", "lanczos", "cubic"])
    ap.add_argument("--up", default="linear", choices=["linear", "cubic", "lanczos"])
    ap.add_argument("--chroma", default="420", choices=list(CHROMA))
    a = ap.parse_args()
    rows, data_dir = load_manifest(a.manifest)
    codec = codec_name(a)
    for q in a.qualities:
        setting, bpp, extras = f"q{q:02d}", {}, {}
        for row in rows:
            ref = read_frame(data_dir, row)
            dec, buf, enc_s, dec_s = code_one(ref, q, a.scale, a.down, a.up, a.chroma)
            write_decoded(data_dir, codec, setting, row, dec)
            header, payload = split_jpeg(buf)
            bpp[row["id"]] = bits_per_pixel(len(buf), row)
            extras[row["id"]] = {"bpp_payload": bits_per_pixel(payload, row),
                                 "psnr": psnr(ref, dec), "ms_ssim": ms_ssim(ref, dec),
                                 "enc_s": enc_s, "dec_s": dec_s}
        save_setting(a.results, codec, setting, bpp, extras,
                     {"codec": codec, "quality": q, **vars(a)})
        print(f"{codec} {setting}: mean {sum(bpp.values()) / len(bpp):.4f} bpp")


if __name__ == "__main__":
    main()
