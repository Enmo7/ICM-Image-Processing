"""Pilot bytes as pure functions (tests/test_pilot.py): packets with their keyframe flag,
1-min groups, and the pooled bytes ratio ours / camera with a cluster-bootstrap interval.

rules/pilot_v1.yaml: "Bytes: HEVC payload on both sides" and "cluster bootstrap over
1-min groups within a camera, 2000 draws, seed 0". Conventions:
- A packet = one access unit of an Annex-B elementary stream (packets.py: ffmpeg's
  framecrc on a raw .hevc; the sizes add up to the file, asserted by the callers).
  framecrc writes ", F=0x.." only for packets whose flags are not exactly "key", so a
  line without it is a keyframe; F with bit 0 set is a keyframe too.
- Group of coded frame n of video v = "v#<int(n / fps // 60)>": the same formula as
  sampling.group_of with 60 s, so a judged frame and the bytes around it share a group.
  A video is one 10-min segment of ONE camera, so every group lies within a camera.
- Pooled ratio = sum of our bytes / sum of the camera's bytes over the same frames.
  Bootstrap draw = groups drawn with replacement (positions into the sorted group
  labels); the ratio is recomputed over the drawn groups. With the same seed and the
  same number of groups, icm.bootstrap.make_draws draws the same group positions as
  the AP bootstrap of scripts/w2/pilot_ap.py (its groups are the same sorted labels).
"""
import numpy as np


def parse_packets(text, stream=0):
    """[(size, is_key)] of `stream` from ffmpeg framecrc output."""
    out = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if int(parts[0]) != stream:
            continue
        flags = [p for p in parts[6:] if p.startswith("F=")]
        key = not flags or bool(int(flags[0][2:], 16) & 1)
        out.append((int(parts[4]), key))
    return out


def key_gaps(keys):
    """Frames between consecutive keyframes (keys = one bool per coded frame)."""
    at = [i for i, k in enumerate(keys) if k]
    return [b - a for a, b in zip(at, at[1:])]


def group_labels(video, n_frames, fps, group_s=60.0):
    """Group label of every coded frame 0..n_frames-1 of one video."""
    return [f"{video}#{int(i / fps // group_s)}" for i in range(n_frames)]


def group_sums(sizes, labels):
    """{group: total bytes}; sizes and labels are per coded frame, same length."""
    if len(sizes) != len(labels):
        raise ValueError(f"{len(sizes)} sizes for {len(labels)} frames")
    out = {}
    for s, g in zip(sizes, labels):
        out[g] = out.get(g, 0) + s
    return out


def camera_of(group):
    """'cam101_04#3' -> 'cam101' (video = camera alias + '_' + segment)."""
    return group.split("#")[0].rsplit("_", 1)[0]


def pooled_ratio(ours, cam, draws=None):
    """Point ratio sum(ours) / sum(cam) over the groups, and the 95% percentile interval
    over `draws` (lists of positions into sorted(groups)). ours, cam: {group: bytes}."""
    if set(ours) != set(cam):
        raise ValueError("ours and camera cover different groups")
    keys = sorted(ours)
    o = np.array([ours[k] for k in keys], float)
    c = np.array([cam[k] for k in keys], float)
    point = float(o.sum() / c.sum())
    if not draws:
        return point, [float("nan"), float("nan")]
    vals = np.array([o[d].sum() / c[d].sum() for d in draws])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, [float(lo), float(hi)]


def per_camera(ours, cam):
    """{camera: sum(ours) / sum(cam)} over each camera's groups (point estimates)."""
    out = {}
    for name in sorted({camera_of(g) for g in cam}):
        gs = [g for g in cam if camera_of(g) == name]
        out[name] = sum(ours[g] for g in gs) / sum(cam[g] for g in gs)
    return out
