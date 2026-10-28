"""HEVC intra baseline: x265 through ffmpeg, constant QP, optionally after downscaling.

    python scripts/codecs/x265.py --manifest data/real/manifest.json --results results/real
        --qps 22 27 32 37 42 47 51 [--chroma 444] [--scale 0.5 --down lanczos --up lanczos]

Why x265 and not VTM: VTM (VVC) is the MPEG-VCM anchor but takes minutes per frame;
x265 is the HEVC anchor most ICM papers report. VTM points can be added at the same QPs.
Choices, all stated in the codec name: --qps constant QP (intra only, not CRF);
--chroma 420 (colour at half resolution, a hidden chroma downscale) or 444; --preset
("medium" is the papers' default). `info=0` drops x265's 2.3 KB "encoder settings" SEI,
which is not picture data and would add ~0.03 bpp per frame. Frames go through pipes
as raw BGR, so the only bytes counted are the HEVC bitstream. Odd sizes are padded by
one replicated row/column for 4:2:0 and cropped back after decoding (padding bits count).
"""
import argparse
import subprocess
import time

import cv2
import imageio_ffmpeg
import numpy as np

from common import (bits_per_pixel, load_manifest, read_frame, save_setting,
                    write_decoded)
from hevc_bytes import split_hevc
from quality import ms_ssim, psnr
from resize import downscale, scale_suffix, upscale

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
PIX = {"420": "yuv420p", "444": "yuv444p"}


def _run(args, data):
    p = subprocess.run([FFMPEG, "-loglevel", "error", *args], input=data,
                       capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors="replace"))
    return p.stdout


def code_one(img, qp, chroma="420", preset="medium", scale=1.0, down="area",
             up="linear"):
    """(decoded image at original size, HEVC bytes, encode s, decode s)."""
    h, w = img.shape[:2]
    small = downscale(img, scale, down)
    sh, sw = small.shape[:2]
    pad_h, pad_w = (sh % 2, sw % 2) if chroma == "420" else (0, 0)
    small = cv2.copyMakeBorder(small, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
    params = f"qp={qp}:keyint=1:info=0:log-level=none"
    t0 = time.perf_counter()
    bits = _run(["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{sw + pad_w}x{sh + pad_h}",
                 "-i", "pipe:0", "-pix_fmt", PIX[chroma], "-c:v", "libx265",
                 "-preset", preset, "-x265-params", params, "-f", "hevc", "pipe:1"],
                small.tobytes())
    t1 = time.perf_counter()
    raw = _run(["-f", "hevc", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "bgr24",
                "pipe:1"], bits)
    t2 = time.perf_counter()
    dec = np.frombuffer(raw, np.uint8).reshape(sh + pad_h, sw + pad_w, 3)[:sh, :sw]
    return upscale(dec, w, h, up), bits, t1 - t0, t2 - t1


def codec_name(a):
    """"x265" plus suffixes for every non-default choice, e.g. x265_s50-lanczos_444."""
    name = "x265" + scale_suffix(a.scale, a.down, a.up)
    name += "_444" if a.chroma == "444" else ""
    return name + ("" if a.preset == "medium" else f"_{a.preset}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--results", required=True, help="e.g. results/real")
    ap.add_argument("--qps", type=int, nargs="+", default=[22, 27, 32, 37, 42, 47, 51])
    ap.add_argument("--chroma", default="420", choices=list(PIX))
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--down", default="area", choices=["area", "lanczos", "cubic"])
    ap.add_argument("--up", default="linear", choices=["linear", "cubic", "lanczos"])
    a = ap.parse_args()
    rows, data_dir = load_manifest(a.manifest)
    codec = codec_name(a)
    for qp in a.qps:
        setting, bpp, extras = f"qp{qp:02d}", {}, {}
        for row in rows:
            ref = read_frame(data_dir, row)
            dec, bits, enc_s, dec_s = code_one(ref, qp, a.chroma, a.preset, a.scale,
                                               a.down, a.up)
            write_decoded(data_dir, codec, setting, row, dec)
            bpp[row["id"]] = bits_per_pixel(len(bits), row)
            extras[row["id"]] = {"bpp_payload": bits_per_pixel(split_hevc(bits)[1], row),
                                 "psnr": psnr(ref, dec), "ms_ssim": ms_ssim(ref, dec),
                                 "enc_s": enc_s, "dec_s": dec_s}
        save_setting(a.results, codec, setting, bpp, extras,
                     {"codec": codec, "qp": qp, "ffmpeg": FFMPEG, **vars(a)})
        print(f"{codec} {setting}: mean {sum(bpp.values()) / len(bpp):.4f} bpp")


if __name__ == "__main__":
    main()
