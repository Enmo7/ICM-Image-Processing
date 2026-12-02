"""Which frames are judged, which 10-s group they belong to, and what bits they carry.

Pure Python (tests/test_w2_sampling.py). Conventions, all as in week 1:
- 1 frame per second = every round(fps)-th decoded frame, counted from frame 0
  (scripts/real/extract_frames.py: stride = round(native / fps_out)). Frame numbers are
  positions in the decoded sequence (decoder with -fps_mode passthrough), identical in
  the source and in every arm because each arm codes exactly those frames.
- bootstrap group = "<alias>#<10-s segment>", segment = int(index / fps // 10); the
  part before '#' is the video, which loco_bd.py uses for leave-one-video-out.
- rate of a sampled frame = the average bits per frame of its GOP over the frame's
  pixels ("the curves charge each sampled frame the average of its GOP",
  scripts/real/stream_rates.py). A long GOP spends most bits in its keyframe; charging
  each frame its own size would make the keyframe sample look ten times dearer.
"""
import math


def stride(fps):
    """Frames between two samples: one per second of media."""
    return max(1, round(fps))


def sample_indices(n_frames, fps):
    """Decoded-frame positions judged: 0, s, 2s, ... below n_frames."""
    return list(range(0, n_frames, stride(fps)))


def expected_samples(n_frames, fps):
    """How many frames the select filter must return (asserted after extraction)."""
    return math.ceil(n_frames / stride(fps)) if n_frames > 0 else 0


def group_of(alias, index, fps, segment_s=10.0):
    """Bootstrap group of a sampled frame."""
    return f"{alias}#{int(index / fps // segment_s)}"


def gop_bpp(sizes, gop, index, width, height):
    """Bits per pixel charged to frame `index`: its GOP's mean frame size, in bits,
    over the frame's pixels. sizes = bytes of every coded frame, in order."""
    k = index // gop
    chunk = sizes[k * gop:(k + 1) * gop]
    if not chunk:
        raise IndexError(f"frame {index} beyond the stream ({len(sizes)} frames)")
    return sum(chunk) * 8 / len(chunk) / (width * height)


def kbit_s(total_bytes, n_frames, fps):
    """Average rate of a whole stream: bytes over its media duration."""
    return total_bytes * 8 / (n_frames / fps) / 1000


def after_switch(switches, sampled, window):
    """Sampled positions within `window` frames after an idle -> active switch
    (switch <= position < switch + window); each position once, sorted."""
    return sorted({s for s in sampled for w in switches if w <= s < w + window})
