"""Byte size of every coded frame of a stream, read with ffmpeg's framecrc muxer.

Why: the rate of a sampled frame is the mean size of its GOP (sampling.gop_bpp), so
the size of every access unit is needed, and there is no ffprobe in this venv
(imageio_ffmpeg ships ffmpeg only). `ffmpeg -i X -c copy -f framecrc -` prints one
line per packet: "stream, dts, pts, duration, size, crc". For an Annex-B .hevc the
parser cuts packets at access units, so packet count = frame count and the sizes add
up to the file (checked by the caller: both are asserted, never assumed).
For a camera's own file (Hikvision .avi) the same call gives its native payload rate.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edge.ingest import FFMPEG                                  # noqa: E402


def parse_framecrc(text, stream=0):
    """Packet sizes of `stream` from framecrc output (comment lines start with '#')."""
    sizes = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if int(parts[0]) == stream:
            sizes.append(int(parts[4]))
    return sizes


def packet_sizes(path, raw_hevc=True, seconds=None):
    """Sizes in bytes of every video packet of `path` (first `seconds` if given)."""
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin",
           *(["-f", "hevc"] if raw_hevc else []), "-i", str(path),
           *(["-t", f"{seconds}"] if seconds else []),
           "-map", "0:v:0", "-c", "copy", "-f", "framecrc", "-"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return parse_framecrc(out)
