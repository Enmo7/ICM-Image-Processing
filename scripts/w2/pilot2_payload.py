"""HEVC payload of Matroska files (pilot v2 live check and replay): bytes and frames of
the elementary stream, so live output and the camera are compared like the offline
pilot (pilot_camera.py: "HEVC payload on both sides", no container bytes).

How: the files, in order, are joined by ffmpeg's concat demuxer and remuxed by stream
copy to ONE temporary Annex-B .hevc (-c copy -f hevc: hevc_mp4toannexb, start codes,
parameter sets in band, the framing of our offline .hevc files); packets.packet_sizes
then gives every access unit's size (asserted to add up to the file). One remux for a
whole run: 300 two-second segments per stream would otherwise be 600 ffmpeg calls.
The temporary file is deleted. Media seconds = frames / fps (25 on these cameras).
"""
import subprocess
from pathlib import Path

from packets import FFMPEG, packet_sizes


def payload(files, tmp_dir):
    """(bytes, frames) of the video payload of `files` played one after the other."""
    files = [Path(f).resolve() for f in files]
    if not files:
        raise ValueError("no files")
    tmp_dir = Path(tmp_dir)
    lst, out = tmp_dir / "payload_list.ffconcat", tmp_dir / "payload.tmp.hevc"
    lst.write_text("ffconcat version 1.0\n" + "".join(
        f"file '{f.as_posix()}'\n" for f in files))
    try:
        subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                        "-f", "concat", "-safe", "0", "-i", str(lst), "-map", "0:v:0",
                        "-c", "copy", "-f", "hevc", str(out)], check=True)
        sizes = packet_sizes(out)
        assert sum(sizes) == out.stat().st_size, f"{files[0].parent}: packets != file"
        return sum(sizes), len(sizes)
    finally:
        out.unlink(missing_ok=True)
        lst.unlink(missing_ok=True)


def kbit_s(nbytes, frames, fps=25.0):
    """Payload rate over the media seconds of these frames."""
    return nbytes * 8 / (frames / fps) / 1000 if frames else float("nan")
