"""Decode the sampled frames of one coded arm (.hevc) to PNG, frame-exact.

Frame n of an arm is frame n of the source: every arm codes every decoded source frame
once, in order (edge/offline.py, scripts/w2/plain.py). So the sampled frames of an arm
are the decoded frames with n % stride == 0, n counted over the DECODED SEQUENCE:
ffmpeg's select filter on a raw Annex-B stream with -fps_mode passthrough (no frame is
duplicated or dropped to fit a frame rate; week 1's Matroska joins did exactly that,
see edge/agreement.py). Two guards make a slip loud instead of silent:
- the stream must hold exactly `n_frames` access units (packet count, packets.py);
- the select filter must return ceil(n_frames / stride) pictures.
Software HEVC decoding (no GPU memory); `-threads` keeps several workers in parallel.
"""
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from packets import packet_sizes
from sampling import expected_samples, stride

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edge.ingest import FFMPEG                                  # noqa: E402


def extract(hevc, n_frames, fps, out_dir, prefix, threads=4):
    """Sampled frames of `hevc` -> out_dir/<prefix>_<frame:06d>.png; returns
    {frame index: path}. Raises if the stream or the selection has the wrong length."""
    got_n = len(packet_sizes(hevc))
    if got_n != n_frames:
        raise RuntimeError(f"{hevc}: {got_n} coded frames, the source has {n_frames}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{prefix}_*.png"):
        old.unlink()                                  # never mix two extractions
    step = stride(fps)
    tmp = out_dir / f"{prefix}_tmp_%06d.png"
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                    "-threads", str(threads), "-f", "hevc", "-i", str(hevc),
                    "-vf", f"select='not(mod(n\\,{step}))'", "-fps_mode", "passthrough",
                    "-compression_level", "1", "-start_number", "0", str(tmp)],
                   check=True)
    got = sorted(out_dir.glob(f"{prefix}_tmp_*.png"))
    if len(got) != expected_samples(n_frames, fps):
        raise RuntimeError(f"{hevc}: {len(got)} sampled frames, expected "
                           f"{expected_samples(n_frames, fps)}")
    return {k * step: p.rename(out_dir / f"{prefix}_{k * step:06d}.png")
            for k, p in enumerate(got)}


def sampled_arrays(hevc, n_frames, fps, width, height, threads=4):
    """The same sampled frames as extract(), as {frame index: HxWx3 BGR array}, with
    no PNG round trip (checked: pixel-identical to cv2.imread of extract()'s PNGs on a
    720p and a 2592x1520 arm, max difference 0). Same two guards."""
    got_n = len(packet_sizes(hevc))
    if got_n != n_frames:
        raise RuntimeError(f"{hevc}: {got_n} coded frames, the source has {n_frames}")
    step = stride(fps)
    raw = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin",
                          "-threads", str(threads), "-f", "hevc", "-i", str(hevc),
                          "-vf", f"select='not(mod(n\\,{step}))'", "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
                         capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)
    if len(frames) != expected_samples(n_frames, fps):
        raise RuntimeError(f"{hevc}: {len(frames)} sampled frames, expected "
                           f"{expected_samples(n_frames, fps)}")
    return {k * step: f for k, f in enumerate(frames)}


def prefetched(jobs, depth=2):
    """sampled_arrays(*job) for each job, in order, decoding up to `depth` streams ahead
    in threads (ffmpeg runs outside the GIL). Why: in q3 software decoding, not the
    judges, bounded the judging (~80 s per 2592x1520 stream with 4 or 16 threads, same
    pixels). Each stream in flight holds its frames in RAM (~2 GB at 2592x1520)."""
    jobs = iter(jobs)
    with ThreadPoolExecutor(depth) as pool:
        queue = deque(pool.submit(sampled_arrays, *j) for _, j in zip(range(depth), jobs))
        while queue:
            frames = queue.popleft().result()
            nxt = next(jobs, None)
            if nxt is not None:
                queue.append(pool.submit(sampled_arrays, *nxt))
            yield frames
