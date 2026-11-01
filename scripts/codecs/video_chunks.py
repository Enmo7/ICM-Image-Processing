"""One-second HEVC chunks: how a real video stream is coded, one piece at a time.

Why chunks: ffmpeg's addroi filter fixes its regions for a whole run and has no timeline
option, so regions that follow moving people need one x265 run per chunk. Each chunk
is a closed group of pictures (GOP): one intra frame, then predicted frames. That is
the structure of a stream with a keyframe every second, so nothing unusual is measured.

Why the offset: the sampled frames sit every 30 frames (0, 30, 60...). A chunk starting
on one would make every evaluated frame an intra frame, which gets far more bits than
the predicted frames of the same chunk, and the score would flatter every codec.
Chunks therefore start half a GOP before each sampled frame (15, 45, 75...), so the
evaluated frame is a predicted frame in the middle of its chunk, and its boxes are half
a GOP old, as they would be on a real encoder. The one exception is frame 0 of each
video: it opens the first chunk, so it stays an intra frame.
"""
import time

import numpy as np

from x265 import _run


def plan_chunks(n_frames, gop=30, offset=15):
    """[(start, end), ...] covering n_frames; the first chunk is the short [0, offset)."""
    starts = [0] + list(range(offset, n_frames, gop))
    return [(s, min(n_frames, starts[i + 1] if i + 1 < len(starts) else n_frames))
            for i, s in enumerate(starts)]


def chunk_index(frame, gop=30, offset=15):
    """Index in plan_chunks() of the chunk that holds `frame`."""
    return 0 if frame < offset else (frame - offset) // gop + 1


def code_chunk(frames, crf, preset="medium", roi=None, gop=30):
    """(decoded frames as an array, HEVC bytes, encode s, decode s).

    frames: BGR arrays of one even size. roi: [(x, y, w, h, qoffset), ...], same rules
    as code_one() in x265.py, applied to the whole chunk."""
    h, w = frames[0].shape[:2]
    vf = ["-vf", ",".join(f"addroi={x:.0f}:{y:.0f}:{bw:.0f}:{bh:.0f}:{q:.4f}"
                          for x, y, bw, bh, q in roi)] if roi else []
    params = (f"crf={crf}:keyint={gop}:min-keyint={gop}:scenecut=0:open-gop=0:"
              "info=0:log-level=none")
    t0 = time.perf_counter()
    bits = _run(["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                 "-r", "30", "-i", "pipe:0", *vf, "-pix_fmt", "yuv420p",
                 "-c:v", "libx265", "-preset", preset, "-x265-params", params,
                 "-f", "hevc", "pipe:1"], np.stack(frames).tobytes())
    t1 = time.perf_counter()
    raw = _run(["-f", "hevc", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "bgr24",
                "pipe:1"], bits)
    t2 = time.perf_counter()
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3), bits, t1 - t0, t2 - t1
