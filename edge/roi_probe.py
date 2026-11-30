"""Does hevc_nvenc honour ffmpeg's addroi side data? Measured, not assumed.

    .venv/Scripts/python -m edge.roi_probe --clip PATH --seconds 20

Encodes the same clip three ways with the live pipeline's encoder settings and
compares bytes:
  plain       no ROI
  roi_up      addroi on the WHOLE frame, qoffset +0.5 (asks for a much higher QP)
  roi_down    addroi on the whole frame, qoffset -0.5 (asks for a much lower QP)
If nvenc honours ROI, roi_up must be clearly smaller and roi_down clearly larger than
plain. libx265 at the same CRF is run as a control: it is known to honour addroi in
CRF mode (memory note x265-roi-findings), so it proves the filter itself is applied.
Each mode is also tried with spatial AQ on, since some encoders apply ROI through AQ.
"""
import argparse
import json
import subprocess

from edge.encode import nvenc_args
from edge.ingest import FFMPEG

ROI = {"plain": None, "roi_up": 0.5, "roi_down": -0.5}


def encoded_bytes(clip, seconds, codec_args, q):
    """Bytes of the elementary HEVC stream for the first `seconds` of clip."""
    vf = ["-vf", f"addroi=0:0:iw:ih:{q}"] if q is not None else []
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(clip), "-t",
           f"{seconds}", "-an", *vf, *codec_args, "-f", "hevc", "pipe:1"]
    out = subprocess.run(cmd, capture_output=True, check=True)
    return len(out.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--cq", type=float, default=30)
    ap.add_argument("--out", default=None, help="optional JSON file for the numbers")
    a = ap.parse_args()
    gop = 300
    setups = {
        "nvenc": nvenc_args(a.cq, gop),
        "nvenc_aq": nvenc_args(a.cq, gop) + ["-spatial-aq", "1"],
        # constant QP: the mode in which an ROI QP-delta map is easiest to apply
        "nvenc_constqp": ["-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "constqp",
                          "-qp", f"{int(a.cq)}", "-g", f"{gop}", "-bf", "0",
                          "-pix_fmt", "yuv420p"],
        "x265_control": ["-c:v", "libx265", "-preset", "veryfast", "-x265-params",
                         f"crf={int(a.cq)}:keyint={gop}:info=0:log-level=none",
                         "-pix_fmt", "yuv420p"],
    }
    result = {}
    for name, args in setups.items():
        result[name] = {k: encoded_bytes(a.clip, a.seconds, args, q) for k, q in ROI.items()}
        r = result[name]
        print(f"{name:14s} plain {r['plain']:>9d}  roi_up {r['roi_up']:>9d} "
              f"({r['roi_up'] / r['plain'] - 1:+.1%})  roi_down {r['roi_down']:>9d} "
              f"({r['roi_down'] / r['plain'] - 1:+.1%})", flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"settings": vars(a), "bytes": result}, f, indent=1)


if __name__ == "__main__":
    main()
