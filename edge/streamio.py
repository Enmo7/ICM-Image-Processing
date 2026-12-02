"""Input command and output pipe helpers of a multi-stream run (streams.py).

Kept apart from the stream loop so each is short and testable without a GPU or video.
Pipe speed matters: one Python thread pulled 2592x1520 BGR frames at 13.6 fps with
Popen's default pipe and read(n), 23.3 fps with readinto(), 32.6-33.3 fps with a
16-64 MB pipe buffer, 57.6 fps as yuv420p (2026-11-30 scratch test, no other thread).
"""
import os
import re
import subprocess
import sys

import numpy as np

from edge.camera import is_live, mask
from edge.ingest import FFMPEG, decoder_cmd
from edge.loopinput import seek_input


def duration_s(source):
    """Container duration of a file in seconds, or None (live, or not printed)."""
    if is_live(source):
        return None
    err = subprocess.run([FFMPEG, "-hide_banner", "-i", str(source)], capture_output=True,
                         text=True, timeout=30).stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else None


def frame_shape(pix_fmt, width, height):
    """numpy shape of one raw frame: BGR (H, W, 3) or I420 (H * 3 / 2, W)."""
    return (height, width, 3) if pix_fmt == "bgr24" else (height * 3 // 2, width)


def popen_big(cmd, frame_bytes, pipe_mb=64):
    """Decoder with a large stdout pipe (Windows: CreatePipe size; default ~4 KB) and an
    unbuffered reader, so a frame needs few ReadFile calls (each one drops the GIL)."""
    if sys.platform != "win32":
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                bufsize=0)
    import _winapi
    import msvcrt
    r, w = _winapi.CreatePipe(None, pipe_mb << 20)
    rfd, wfd = msvcrt.open_osfhandle(r, os.O_RDONLY), msvcrt.open_osfhandle(w, 0)
    try:
        proc = subprocess.Popen(cmd, stdout=wfd, stderr=subprocess.PIPE)
    finally:
        os.close(wfd)                  # the child holds its copy; EOF when it exits
    proc.stdout = open(rfd, "rb", buffering=0)
    return proc


def read_exact(f, n):
    """A fresh bytearray of exactly n bytes from f, or None at end of stream."""
    buf = bytearray(n)
    mv, got = memoryview(buf), 0
    while got < n and (k := f.readinto(mv[got:])):
        got += k
    return buf if got == n else None


def resume_cmd(source, hwaccel, loop, fps, dur, pix_fmt="bgr24", start_s=0.0,
               list_path=None):
    """make_cmd for ResilientIngest: a FILE starts start_s into the clip and a restarted
    one resumes where it stopped (modulo the clip length when looping; loopinput.py says
    why a looped one uses a rotated concat list, not -ss); live simply reconnects."""
    def make(frames):
        cmd = decoder_cmd(source, hwaccel, None, loop, pix_fmt)
        if is_live(source):
            return cmd
        at = start_s + frames / fps
        at = at % dur if (loop and dur) else at
        return seek_input(cmd, source, round(at, 3), loop, list_path)
    return make


def redact(text, source, sid):
    """Stored text names a FILE source by its id (alias) only: the Hikvision exports'
    file names identify the site, and run.json / sidecars get copied around. A live URL
    is kept, masked (camera.mask hides user:password)."""
    if is_live(source):
        return mask(text)
    whole = (str(source), str(source).replace("\\", "/"), os.path.basename(source))
    for s in sorted(set(whole), key=len, reverse=True):     # whole path before its name
        text = text.replace(s, f"<{sid}>")
    return mask(text)


def write_all(pipe, frame):
    """Write one frame without the tobytes() copy; loop because a raw write may be short."""
    mv = memoryview(np.ascontiguousarray(frame)).cast("B")
    while mv:
        mv = mv[pipe.write(mv):]
