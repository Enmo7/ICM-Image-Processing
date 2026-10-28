"""HEVC intra baseline: x265 through ffmpeg, constant QP or CRF, optionally downscaled.

    python scripts/codecs/x265.py --manifest data/real/manifest.json --results results/real
        --qps 22 27 32 37 42 47 51 [--chroma 444] [--scale 0.5 --down lanczos --up lanczos]
    python scripts/codecs/x265.py ... --crfs 22 27 32 37 42 47       # CRF instead of QP

Why x265 and not VTM: VTM (VVC) is the MPEG-VCM anchor but takes minutes per frame;
x265 is the HEVC anchor most ICM papers report. VTM points can be added at the same QPs.
Choices, all stated in the codec name: --qps constant QP (intra only, the papers'
anchor) or --crfs (x265's rate control with adaptive quantisation; the only mode in
which per-region QP offsets work, so the ROI oracle in x265_roi.py uses it and is
compared against the CRF anchor); --chroma 420 (colour at half resolution, a hidden
chroma downscale) or 444; --preset ("medium" is the papers' default). `info=0` drops
x265's 2.3 KB "encoder settings" SEI, which would add ~0.03 bpp per frame. Frames go
through pipes as raw BGR, so the only bytes counted are the HEVC bitstream. Odd sizes
are padded by one replicated row/column for 4:2:0 and cropped back after decoding.
The command-line loop lives in x265_run.py (shared with the ROI oracle).
"""
import subprocess
import time

import cv2
import imageio_ffmpeg
import numpy as np

from resize import downscale, scale_suffix, upscale

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
PIX = {"420": "yuv420p", "444": "yuv444p"}


def _run(args, data):
    p = subprocess.run([FFMPEG, "-loglevel", "error", *args], input=data,
                       capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors="replace"))
    return p.stdout


def code_one(img, rate, chroma="420", preset="medium", scale=1.0, down="area",
             up="linear", roi=None):
    """(decoded image at original size, HEVC bytes, encode s, decode s).

    rate: "qp=32" or "crf=28".  roi: [(x, y, w, h, qoffset), ...] in ORIGINAL pixels,
    qoffset in [-1, 1] (x 51 = QP units); first region wins where they overlap."""
    h, w = img.shape[:2]
    small = downscale(img, scale, down)
    sh, sw = small.shape[:2]
    pad_h, pad_w = (sh % 2, sw % 2) if chroma == "420" else (0, 0)
    small = cv2.copyMakeBorder(small, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
    vf = ["-vf", ",".join(f"addroi={x * scale:.0f}:{y * scale:.0f}:{bw * scale:.0f}:"
                          f"{bh * scale:.0f}:{q:.4f}" for x, y, bw, bh, q in roi)
          ] if roi else []
    t0 = time.perf_counter()
    bits = _run(["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{sw + pad_w}x{sh + pad_h}",
                 "-i", "pipe:0", *vf, "-pix_fmt", PIX[chroma], "-c:v", "libx265",
                 "-preset", preset, "-x265-params",
                 f"{rate}:keyint=1:info=0:log-level=none", "-f", "hevc", "pipe:1"],
                small.tobytes())
    t1 = time.perf_counter()
    raw = _run(["-f", "hevc", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "bgr24",
                "pipe:1"], bits)
    t2 = time.perf_counter()
    dec = np.frombuffer(raw, np.uint8).reshape(sh + pad_h, sw + pad_w, 3)[:sh, :sw]
    return upscale(dec, w, h, up), bits, t1 - t0, t2 - t1


def codec_name(a, base="x265"):
    """Base plus suffixes for every non-default choice, e.g. x265_crf_s50-lanczos_444."""
    name = base + ("_crf" if a.crfs else "") + scale_suffix(a.scale, a.down, a.up)
    name += "_444" if a.chroma == "444" else ""
    return name + ("" if a.preset == "medium" else f"_{a.preset}")


if __name__ == "__main__":
    import argparse
    from x265_run import add_args, run
    parser = argparse.ArgumentParser()
    add_args(parser)
    args = parser.parse_args()
    points = ([(f"crf{c:02d}", f"crf={c}") for c in args.crfs] if args.crfs
              else [(f"qp{q:02d}", f"qp={q}") for q in args.qps])
    run(args, codec_name(args), points)
