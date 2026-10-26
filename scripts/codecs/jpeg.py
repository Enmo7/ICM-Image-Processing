"""JPEG baseline (OpenCV / libjpeg), optionally after downscaling.

    python scripts/codecs/jpeg.py --manifest data/real/manifest.json --dataset real
        --qualities 10 20 30 50 70 90 [--scale 0.5]

Why JPEG first: it needs no external encoder, runs in seconds, and its blocking
artefacts at low quality are the classic way small objects vanish. It is the weakest
anchor; x265 (HEVC) is the main classical anchor.

--scale < 1 reproduces the "downscale, code, upscale" baseline of Le et al.: the image
is shrunk with INTER_AREA (the correct filter for shrinking), coded, decoded, and
enlarged back with INTER_LINEAR so the detector sees the original geometry.
Bits are still divided by the ORIGINAL pixel count.
"""
import argparse

import cv2

from common import (bits_per_pixel, load_manifest, read_frame, save_bpp,
                    write_decoded)


def code_one(img, quality, scale):
    """(decoded image at original size, number of coded bytes)."""
    h, w = img.shape[:2]
    small = img if scale == 1 else cv2.resize(
        img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if scale != 1:
        dec = cv2.resize(dec, (w, h), interpolation=cv2.INTER_LINEAR)
    return dec, len(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--dataset", required=True, help="results/<dataset>/...")
    ap.add_argument("--qualities", type=int, nargs="+", default=[10, 20, 30, 50, 70, 90])
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    rows, data_dir = load_manifest(a.manifest)
    codec = "jpeg" if a.scale == 1 else f"jpeg_s{int(a.scale * 100)}"
    for q in a.qualities:
        setting, bpp = f"q{q:02d}", {}
        for row in rows:
            dec, n_bytes = code_one(read_frame(data_dir, row), q, a.scale)
            write_decoded(data_dir, codec, setting, row, dec)
            bpp[row["id"]] = bits_per_pixel(n_bytes, row)
        save_bpp(a.dataset, codec, setting, bpp)
        print(f"{codec} {setting}: mean {sum(bpp.values()) / len(bpp):.4f} bpp")


if __name__ == "__main__":
    main()
