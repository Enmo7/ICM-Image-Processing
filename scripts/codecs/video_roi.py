"""Regions for one video chunk, from the light detector's boxes on the chunk's first frame.

A box of the chosen size bins is grown by `margin` pixels, since the person moves during
the chunk and detectors use context. The offsets follow the rules in x265_roi.py: first
region wins, so boxes come before the background, and qoffset x 51 = QP units.
"""
import json
from collections import defaultdict
from pathlib import Path

import icm.sizes as sizes


def chunk_boxes(chunks_manifest, boxes_file, bins, margin):
    """{(video, start frame): [(x, y, w, h), ...]} from the light detector's output."""
    rows = {r["id"]: r for r in json.loads(Path(chunks_manifest).read_text())}
    out = defaultdict(list)
    for a in json.loads(Path(boxes_file).read_text())["annotations"]:
        if a.get("iscrowd", 0) or sizes.size_label(a["area"]) not in bins:
            continue
        x, y, w, h = a["bbox"]
        r = rows[a["image_id"]]
        out[r["video"], r["frame"]].append((max(0.0, x - margin), max(0.0, y - margin),
                                            w + 2 * margin, h + 2 * margin))
    return out


def regions(boxes, row, setting):
    """ROI list of one chunk, or None for the plain anchor. setting: (delta, background)."""
    if setting is None:
        return None
    d, b = setting
    return [(x, y, w, h, -d / 51) for x, y, w, h in boxes] + [
        (0, 0, row["width"], row["height"], b / 51)]


def _chain(roi):
    """addroi filters for one region list ('' for none); boxes first, so they win."""
    return ",".join(f"addroi={x:.0f}:{y:.0f}:{bw:.0f}:{bh:.0f}:{q:.4f}"
                    for x, y, bw, bh, q in roi or [])


def roi_args(segments, fps=30):
    """ffmpeg arguments that give each segment of a GOP its own regions.

    segments: [(n_frames, roi or None), ...] in frame order. Why: a long GOP spans many
    one-second box updates, but addroi fixes its regions for the whole run and has no
    timeline option. So the input is split, each piece trimmed to its frames and given
    its own addroi, and the pieces are concatenated again before the ONE x265 encoder,
    which therefore still sees a single GOP. setpts restarts each piece at 0 because
    concat requires it; concat then lays the pieces end to end, so the timestamps
    reaching x265 are the original 1/fps steps. concat does not pass the frame rate on,
    and ffmpeg then assumes 25 fps and DROPS frames to fit (measured: 11 of 12 frames
    left), so fps=<fps> restates it; with exact 1/fps timestamps it drops nothing (the
    tests check the split form is bit-exact). One segment = the plain -vf form."""
    chains = [_chain(roi) for _, roi in segments]
    if not any(chains):
        return []
    if len(segments) == 1:
        return ["-vf", chains[0]]
    k, start = len(segments), 0
    graph = [f"[0:v]split={k}" + "".join(f"[s{i}]" for i in range(k))]
    for i, ((n, _), chain) in enumerate(zip(segments, chains)):
        graph.append(f"[s{i}]trim=start_frame={start}:end_frame={start + n},"
                     f"setpts=PTS-STARTPTS" + (f",{chain}" if chain else "") + f"[v{i}]")
        start += n
    graph.append("".join(f"[v{i}]" for i in range(k)) + f"concat=n={k}:v=1:a=0,fps={fps}[out]")
    return ["-filter_complex", ";".join(graph), "-map", "[out]"]
