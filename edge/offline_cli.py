"""Command line of edge.offline and the encoder arguments of each quality setting.

Kept apart so offline.py stays one readable loop. The NVENC settings are the live
pipeline's (edge/encode.nvenc_args: p5, hq, VBR, no B-frames, no scene-cut keyframes,
10-s GOP); only the quality knob differs:
  cqQ   -> constant quality Q (-cq Q -b:v 0), the curves' grid
  kbpsR -> VBR with an average target of R kbit/s (-b:v Rk, no CQ), for the viewing
           folder: plain NVENC at the same average rate as a ROI file
"""
import argparse
from pathlib import Path

from edge.encode import nvenc_args

YOLO26S = Path(__file__).resolve().parents[1] / "weights" / "yolo26s.pt"


def codec_args(q, gop):
    """hevc_nvenc arguments of the live pipeline for 'cqQ', or VBR at 'kbpsR'."""
    if q.startswith("cq"):
        return nvenc_args(float(q[2:]), gop)
    args = nvenc_args(0, gop)                      # -cq 0 = no quality target
    args[args.index("-b:v") + 1] = f"{float(q[4:]):g}k"
    return args


def parse(argv=None):
    ap = argparse.ArgumentParser(description="offline deterministic edge encode")
    ap.add_argument("--file", required=True)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", action="append", required=True, help="MODE:q1,q2")
    ap.add_argument("--boxes", default=None, help="detection cache (read or written)")
    ap.add_argument("--weights", default=str(YOLO26S))
    # encoder detector input size and score threshold: q1 ran 640 / 0.25 (the live
    # defaults); rules/video_w2_q3.yaml tests 1280 / 0.25 and 1280 / 0.10
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--gop-s", type=float, default=10)
    ap.add_argument("--vram-gib", type=float, default=0.8)
    ap.add_argument("--log", default="offline_log.json")
    ap.add_argument("--multi", action="store_true",
                    help="one encoder process per arm, split to its qualities")
    return ap.parse_args(argv)
