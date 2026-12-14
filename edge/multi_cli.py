"""Command line of the multi-stream run (edge/multi.py), for smoke and timing runs.

    .venv/Scripts/python -m edge.multi_cli --alias hik_sos1 hik_exit --loop --seconds 600 --name k2
    .venv/Scripts/python -m edge.multi_cli --alias pub_bkk11 pub_bkk11 pub_bkk11 --loop
        --offset-s 17 --seconds 600 --name k3_1080      (ids pub_bkk11, _2, _3; one line)
    .venv/Scripts/python -m edge.multi_cli --camera --name live    # + reconnect forever

Sources: --alias names from data/w2_sources.local.json (git-ignored, alias -> file in
data/), so ids, folders and printed lines carry the alias, never the camera export's
file name; a repeated id gets _2, _3 (K copies of one clip), and --offset-s starts copy
i that many seconds later so copies are not in lockstep. --files get ids s0, s1, ...;
--camera adds the site camera ("cam", URL from config/camera.local.env, always masked),
--cams 102 202 NVR channels ("cam102", ...), --urls other live URLs (multi_sources.py).
--no-roi = the plain profile: no detector, no smoothing, one ffmpeg per stream
(plainproc.py; --plain-relay = frames through Python, as before 2026-12-02); --clip-s 180
loops a cut of the first 180 s (clipcut.py). Decode on the CPU unless --nvdec.
Defaults match edge.run (cli.py): CQ 30, 10-s GOP, 2-s Matroska segments, shrink 8,
boxes older than 2 s -> sharp; detector = pick_weights() (yolo26s first), fp16, 640 px;
raw frames travel as yuv420p (half of BGR's bytes);
--vram-gib 1.5 caps torch for the whole process (raise it only for a "no cap" max K).
--keep-hours 72 / --max-gb 100: a thread deletes the oldest finished segments (retention.py).
"""
import argparse
from pathlib import Path

from edge import retention
from edge.cli import ROOT_OUT
from edge.multi import run
from edge.multi_sources import ALIASES, sources, unique  # noqa: F401 (re-exported)


def parse(argv=None):
    ap = argparse.ArgumentParser(description="multi-stream real-time edge pipeline")
    ap.add_argument("--alias", nargs="+", help="names from data/w2_sources.local.json")
    ap.add_argument("--files", nargs="+", help="local clips, replayed at real speed")
    ap.add_argument("--urls", nargs="+", help="live stream URLs (masked in all output)")
    ap.add_argument("--camera", action="store_true", help="add the site camera")
    ap.add_argument("--cams", nargs="+", help="NVR channels, e.g. 102 202 (sub-streams)")
    ap.add_argument("--loop", action="store_true", help="loop file sources")
    ap.add_argument("--clip-s", type=float, default=None, help="loop only the first N s")
    ap.add_argument("--seconds", type=float, default=None, help="wall-clock run length")
    ap.add_argument("--name", default="multi")
    ap.add_argument("--out", default=ROOT_OUT)
    ap.add_argument("--weights", default=None, help="default: edge.detect.pick_weights")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--detect-s", type=float, default=0.5, help="shared batch period, s")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--cq", type=float, default=30)
    ap.add_argument("--gop-s", type=float, default=10)
    ap.add_argument("--seg-s", type=float, default=2)
    ap.add_argument("--seg-format", default="matroska", choices=["matroska", "mpegts"])
    ap.add_argument("--max-age-s", type=float, default=2.0)
    ap.add_argument("--down", type=int, default=8)
    ap.add_argument("--no-roi", action="store_true", help="plain NVENC: no detector")
    ap.add_argument("--plain-relay", action="store_true",
                    help="plain frames through Python (before 2026-12-02; plainproc.py)")
    ap.add_argument("--nvdec", action="store_true", help="NVDEC decode (default: CPU)")
    ap.add_argument("--no-hwaccel", action="store_true", help="CPU decode (the default)")
    ap.add_argument("--pix-fmt", default="yuv420p", choices=["yuv420p", "bgr24"],
                    help="raw frames on the pipes; yuv420p = half the bytes (smooth420.py)")
    ap.add_argument("--offset-s", type=float, default=0.0,
                    help="stream i starts i * this many s into its clip (files)")
    ap.add_argument("--queue-s", type=float, default=1.0, help="frames buffered, s")
    ap.add_argument("--vram-gib", type=float, default=1.5, help="torch cap, whole process")
    ap.add_argument("--stall-s", type=float, default=30.0, help="silent input -> reconnect")
    ap.add_argument("--reconnect-files", action="store_true",
                    help="restart a FILE decoder that died (test of the reconnect path)")
    ap.add_argument("--keep-hours", type=float, default=None,
                    help="delete finished segments older than this (edge/retention.py)")
    ap.add_argument("--max-gb", type=float, default=None,
                    help="and keep this run's finished segments under this many GB")
    for k, v in (("margin-frac", 0.15), ("margin-px", 8.0), ("head-frac", 0.30),
                 ("large-frac", 0.40), ("body-keep", 0.5)):         # boxes.keep_map
        ap.add_argument(f"--{k}", type=float, default=v)
    a = ap.parse_args(argv)
    a.box_args = {k: getattr(a, k) for k in ("margin_frac", "margin_px", "head_frac",
                                              "large_frac", "body_keep")}
    # CPU decode by default (2026-12-02 timing, results/w2/realtime_e1.txt): with NVDEC
    # each stream opens a 2nd CUDA context (decoder + encoder); 6 x 1080p then stalled
    # the encoders (write p95 ~100 ms, 1026 drops) and held 2092 MiB; CPU decode: 0
    # drops, 876 MiB, CPU 7.3 % of 80 cores.
    a.no_hwaccel = not a.nvdec
    return a


def main(argv=None):
    a = parse(argv)
    retention.start(Path(a.out) / a.name, a.keep_hours, a.max_gb)   # off unless one is given
    run(a, sources(a))


if __name__ == "__main__":
    main()
