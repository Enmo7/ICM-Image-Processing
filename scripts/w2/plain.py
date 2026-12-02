"""Plain hevc_nvenc (the anchor arm) from ONE ffmpeg process, no Python in the loop.

Why it is the same stream as edge.offline's plain arm: offline decodes with NVDEC to
raw BGR (edge/offline_io.decoder_cmd: -hwaccel cuda, -t, -fps_mode passthrough,
bgr24) and pipes it to an encoder that converts BGR -> yuv420p and runs hevc_nvenc.
Here the same decoder output goes through `format=bgr24` inside one process and the
same encoder arguments (edge/offline_cli.codec_args) convert it back: the same two
swscale conversions with the same defaults. Speed: ~200 fps at 1080p vs ~45 fps
through the Python pipe. Whole-clip check at CQ 38 (scripts/w2/checks.py): md5-
identical on the six 30/22.25 fps H.264 sources, but NOT on pub_dvo_fbangoy (29.97
fps) and the three Hikvision AVIs: only the keyframe packets differed, by 1-6
bytes (not inspected; presumably VUI timing taken from the source timestamps), pictures
identical. Those four videos' plain grids were re-coded through the pipe
(scripts/w2/redo_plain.sh), so every plain stream measured is the pipe's.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edge.ingest import FFMPEG                                  # noqa: E402
from edge.offline_cli import codec_args                         # noqa: E402


def plain_cmd(source, seconds, q, gop, out):
    """ffmpeg argv: NVDEC decode -> BGR -> hevc_nvenc (quality q) -> elementary out."""
    return [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-hwaccel", "cuda", "-i", str(source),
            *(["-t", f"{seconds}"] if seconds else []), "-an", "-fps_mode", "passthrough",
            "-vf", "format=bgr24", *codec_args(q, gop), "-f", "hevc", str(out)]
