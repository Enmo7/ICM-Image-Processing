"""Ingest: one ffmpeg process decodes the stream into raw BGR frames on a pipe.

Why one ffmpeg process and not OpenCV's VideoCapture: ffmpeg gives NVDEC hardware
decode (-hwaccel cuda), RTSP over TCP, and the same decoder for the live camera and
for a file replayed at real speed (-re), so the test and the deployment share one path.

A reader thread pulls exactly W*H*3 bytes per frame and hands (seq, t_arrival, frame)
to a DropQueue, which never blocks (see dropqueue.py). seq numbers every decoded frame,
dropped or not, so later analysis can map an output frame back to its source frame.
"""
import re
import subprocess
import threading
import time

import imageio_ffmpeg
import numpy as np

from edge.camera import is_live, mask

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def parse_stream(err):
    """(width, height, fps) from ffmpeg's first 'Video:' line, or None. fps = the TBR
    when printed: the raw pipe is constant-rate at the tbr (ffmpeg duplicates frames to
    reach it). The site clip says '29.97 fps, 30 tbr' and gave 5400 frames in 180 s, so
    the old 29.97 label made media time 0.1 % longer than wall time."""
    m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})[^\r\n]*", err)
    rate = m and (re.search(r"([\d.]+) tbr", m[0]) or re.search(r"([\d.]+) fps", m[0]))
    return (int(m[1]), int(m[2]), float(rate[1])) if rate else None


def probe(source, timeout=30):
    """(width, height, fps) of the first video stream. A TimeoutExpired message holds
    the whole command line, password included, so it is replaced by a masked error
    with its context suppressed (from None) and never reaches a traceback."""
    args = [FFMPEG, "-hide_banner"] + (["-rtsp_transport", "tcp"]
                                       if str(source).startswith("rtsp") else [])
    try:
        err = subprocess.run(args + ["-i", str(source)], capture_output=True, text=True,
                             timeout=timeout).stderr
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"probe timed out after {timeout} s: {mask(source)}") from None
    got = parse_stream(err)
    if not got:
        raise RuntimeError("cannot probe stream: " + mask(err[-400:]))
    return got


def decoder_cmd(source, hwaccel=True, seconds=None, loop=False, pix_fmt="bgr24"):
    """ffmpeg args: live -> low-delay RTSP/TCP; file -> -re; yuv420p = half the bytes."""
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin"]
    if is_live(source):
        cmd += ["-fflags", "nobuffer", "-flags", "low_delay"]
        cmd += ["-rtsp_transport", "tcp"] if str(source).startswith("rtsp") else []
    else:
        cmd += ["-re"] + (["-stream_loop", "-1"] if loop else [])
    cmd += ["-hwaccel", "cuda"] if hwaccel else []
    cmd += ["-i", str(source)] + (["-t", f"{seconds}"] if seconds else [])
    return cmd + ["-an", "-f", "rawvideo", "-pix_fmt", pix_fmt, "pipe:1"]


class Ingest(threading.Thread):
    """Runs the decoder and fills `queue`; `frames` counts every frame decoded."""

    def __init__(self, cmd, width, height, queue):
        super().__init__(daemon=True)
        self.cmd, self.size, self.queue = cmd, (height, width, 3), queue
        self.frames, self.t_first, self.t_last, self.stderr, self.proc = 0, None, None, "", None

    def run(self):
        n = self.size[0] * self.size[1] * 3
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, bufsize=n * 4)
        threading.Thread(target=self._drain_err, daemon=True).start()
        while True:
            buf = self.proc.stdout.read(n)
            if not buf or len(buf) < n:            # end of file or stream lost
                break
            now = time.perf_counter()
            self.t_first = self.t_first or now
            self.t_last = now
            self.queue.put((self.frames, now,
                            np.frombuffer(buf, np.uint8).reshape(self.size)))
            self.frames += 1
        self.proc.wait()
        self.queue.close()

    def _drain_err(self):
        """Keep stderr flowing (a full pipe would stall ffmpeg); store it MASKED."""
        self.stderr = mask(self.proc.stderr.read().decode("utf-8", "replace"))

    def span(self):
        """Seconds from the first to the last decoded frame (0 if fewer than two)."""
        return (self.t_last - self.t_first) if self.t_first else 0.0

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
