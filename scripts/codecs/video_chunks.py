"""Closed-GOP HEVC chunks: how a real video stream is coded, one piece at a time.

Why chunks: ffmpeg's addroi filter fixes its regions for a whole run, so regions that
follow moving people need one x265 run per GOP (and, inside a long GOP, one region set
per one-second segment: video_roi.roi_args). Each chunk is a closed group of pictures
(GOP): one intra frame, then predicted frames. With a 1-s GOP that is the structure of
a stream with a keyframe every second; --gop-seconds 10 gives one every ten seconds.

Why the offset: the sampled frames sit every 30 frames (0, 30, 60...). A chunk starting
on one would make every evaluated frame an intra frame, which gets far more bits than
the predicted frames of the same chunk, and the score would flatter every codec.
Chunks therefore start half a second before a sampled frame (15, 45, 75... for 1 s;
15, 315, 615... for 10 s), so no evaluated frame is an intra frame except frame 0 of
each video, which opens the first, short chunk [0, 15).
"""
import time

import cv2
import numpy as np

from ffmpeg_pipe import stream_frames
from video_roi import roi_args
from x265 import _run


def plan_chunks(n_frames, gop=30, offset=15):
    """[(start, end), ...] covering n_frames; the first chunk is the short [0, offset)."""
    starts = [0] + list(range(offset, n_frames, gop))
    return [(s, min(n_frames, starts[i + 1] if i + 1 < len(starts) else n_frames))
            for i, s in enumerate(starts)]


def chunk_index(frame, gop=30, offset=15):
    """Index in plan_chunks() of the chunk that holds `frame`."""
    return 0 if frame < offset else (frame - offset) // gop + 1


def x265_params(crf, gop, threads=None):
    """x265 settings of one chunk. threads caps x265's thread pool (pools=N) so several
    encoders can share the machine with a live test; frame-threads is then fixed to
    N // 2 (what x265 picks itself for small pools) so the bitstream does not depend on
    how many cores the machine has. Without threads x265 uses every core, as before."""
    p = f"crf={crf}:keyint={gop}:min-keyint={gop}:scenecut=0:open-gop=0:info=0"
    if threads:
        p += f":pools={threads}:frame-threads={max(1, threads // 2)}"
    return p + ":log-level=none"


def encode_chunk(frames, crf, preset="medium", segments=None, gop=30, threads=None):
    """(HEVC bytes, encode s) of one closed GOP.

    frames: BGR arrays of one even size. segments: [(n_frames, roi or None), ...] that
    cover the frames in order (roi as in code_one() of x265.py); None = no regions."""
    h, w = frames[0].shape[:2]
    t0 = time.perf_counter()
    bits = stream_frames(
        ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "30",
         "-i", "pipe:0", *roi_args(segments or [(len(frames), None)]),
         "-pix_fmt", "yuv420p", "-c:v", "libx265", "-preset", preset,
         "-x265-params", x265_params(crf, gop, threads), "-f", "hevc", "pipe:1"], frames)
    return bits, time.perf_counter() - t0


def decode_chunk(bits, w, h, keep=None):
    """(decoded frames [n, h, w, 3], decode s); keep = frame positions to return (all if
    None), selected inside ffmpeg so a 10-s GOP never sits in memory decoded."""
    sel = (["-vf", "select='" + "+".join(f"eq(n,{k})" for k in keep) + "'",
            "-fps_mode", "passthrough"] if keep is not None else [])
    t0 = time.perf_counter()
    raw = _run(["-f", "hevc", "-i", "pipe:0", *sel, "-f", "rawvideo", "-pix_fmt", "bgr24",
                "pipe:1"], bits)
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3), time.perf_counter() - t0


def code_chunk(frames, crf, preset="medium", roi=None, gop=30):
    """(all decoded frames, HEVC bytes, encode s, decode s) with one region list for the
    whole chunk: the one-second recipe of the 2026-11-02 study, kept as it was."""
    bits, enc_s = encode_chunk(frames, crf, preset, [(len(frames), roi)], gop)
    h, w = frames[0].shape[:2]
    dec, dec_s = decode_chunk(bits, w, h)
    return dec, bits, enc_s, dec_s


def read_chunks(path, plan):
    """Yield (index, start, frames) for every chunk of the plan, reading the video once
    in order (OpenCV decode, BGR: the same pixels the reference PNGs were cut from)."""
    cap = cv2.VideoCapture(str(path))
    for k, (start, end) in enumerate(plan):
        yield k, start, [f for f in (cap.read()[1] for _ in range(end - start))
                         if f is not None]
    cap.release()


def video_plan(path, gop=30, offset=15):
    """plan_chunks() of a video file, from the frame count its container states."""
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return plan_chunks(n, gop, offset)
