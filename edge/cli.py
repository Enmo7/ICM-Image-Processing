"""Command line of edge.run, kept apart so run.py stays one readable loop.

Defaults are the plan's: detection every 0.5 s, keyframe every 10 s, 2-s segments,
constant quality 30, background shrunk 8x, VRAM cap 1.5 GiB (shared card).
"""
import argparse

ROOT_OUT = "data/camera/out"     # under data/: git-ignored, site pixels stay private


def parse(argv=None):
    ap = argparse.ArgumentParser(description="real-time edge ROI pipeline")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera", action="store_true",
                     help="ICM_CAMERA_URL from config/camera.local.env")
    src.add_argument("--file", help="local clip, replayed at real speed (-re)")
    ap.add_argument("--seconds", type=float, default=None, help="stop after this long")
    ap.add_argument("--loop", action="store_true", help="loop a short clip (file only)")
    ap.add_argument("--name", default="run", help="output folder under --out")
    ap.add_argument("--out", default=ROOT_OUT)
    ap.add_argument("--cq", type=float, default=30, help="NVENC constant quality")
    ap.add_argument("--gop-s", type=float, default=10, help="keyframe interval, s")
    ap.add_argument("--seg-s", type=float, default=2, help="segment length, s")
    ap.add_argument("--seg-format", default="matroska", choices=["matroska", "mpegts"],
                    help="mkv: ~1-3 %% container overhead; mpegts: 15-37 %% (encode.py)")
    ap.add_argument("--max-age-s", type=float, default=2.0,
                    help="boxes older than this (detector hung) -> do not smooth")
    ap.add_argument("--detect-s", type=float, default=0.5, help="detection period, s")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--down", type=int, default=8, help="background shrink factor")
    ap.add_argument("--no-roi", action="store_true", help="no smoothing (baseline)")
    ap.add_argument("--no-hwaccel", action="store_true", help="software decode")
    ap.add_argument("--queue", type=int, default=30, help="frames buffered (1 s)")
    ap.add_argument("--vram-gib", type=float, default=1.5)
    # keep-map geometry (boxes.keep_map)
    ap.add_argument("--margin-frac", type=float, default=0.15)
    ap.add_argument("--margin-px", type=float, default=8.0)
    ap.add_argument("--head-frac", type=float, default=0.30)
    ap.add_argument("--large-frac", type=float, default=0.40)
    ap.add_argument("--body-keep", type=float, default=0.5)
    a = ap.parse_args(argv)
    if a.loop and a.camera:
        ap.error("--loop is for files")
    a.box_args = {"margin_frac": a.margin_frac, "margin_px": a.margin_px,
                  "head_frac": a.head_frac, "large_frac": a.large_frac,
                  "body_keep": a.body_keep}
    return a


def run_settings(a, masked_source, w, h, fps, weights, every):
    """The settings block of run.json and of every sidecar (source already masked)."""
    return {"source": masked_source, "size": [w, h], "fps": fps, "cq": a.cq,
            "gop_s": a.gop_s, "seg_s": a.seg_s, "roi": not a.no_roi, "down": a.down,
            "weights": weights, "detect_every": every, "max_age_s": a.max_age_s,
            "seg_format": a.seg_format, **a.box_args}
