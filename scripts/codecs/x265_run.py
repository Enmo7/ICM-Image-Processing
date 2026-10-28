"""The command-line loop shared by x265.py and x265_roi.py: arguments, frames, outputs.

run() codes every manifest row at every setting, saves the decoded PNG, and records
per image: bpp (whole stream), bpp_payload (slice data only), PSNR, MS-SSIM and the
encode/decode seconds. `roi_of(row)` lets the oracle hand code_one() a list of
regions for that frame; the plain anchor passes none.
"""
from common import (bits_per_pixel, load_manifest, read_frame, save_setting,
                    write_decoded)
from hevc_bytes import split_hevc
from quality import ms_ssim, psnr
from x265 import FFMPEG, PIX, code_one


def add_args(ap):
    """The flags every x265-based script shares."""
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--results", required=True, help="e.g. results/real")
    ap.add_argument("--qps", type=int, nargs="+", default=[22, 27, 32, 37, 42, 47, 51])
    ap.add_argument("--crfs", type=int, nargs="*", default=None)
    ap.add_argument("--chroma", default="420", choices=list(PIX))
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--down", default="area", choices=["area", "lanczos", "cubic"])
    ap.add_argument("--up", default="linear", choices=["linear", "cubic", "lanczos"])


def run(a, codec, settings, roi_of=lambda row: None):
    """settings: [(name, rate string)]; roi_of(row) gives a row's regions (or None)."""
    rows, data_dir = load_manifest(a.manifest)
    for setting, rate in settings:
        bpp, extras = {}, {}
        for row in rows:
            ref = read_frame(data_dir, row)
            dec, bits, enc_s, dec_s = code_one(ref, rate, a.chroma, a.preset, a.scale,
                                               a.down, a.up, roi_of(row))
            write_decoded(data_dir, codec, setting, row, dec)
            bpp[row["id"]] = bits_per_pixel(len(bits), row)
            extras[row["id"]] = {"bpp_payload": bits_per_pixel(split_hevc(bits)[1], row),
                                 "psnr": psnr(ref, dec), "ms_ssim": ms_ssim(ref, dec),
                                 "enc_s": enc_s, "dec_s": dec_s}
        save_setting(a.results, codec, setting, bpp, extras,
                     {"codec": codec, "rate": rate, "ffmpeg": FFMPEG, **vars(a)})
        print(f"{codec} {setting}: mean {sum(bpp.values()) / len(bpp):.4f} bpp")
