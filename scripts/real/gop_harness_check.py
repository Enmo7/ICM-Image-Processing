"""Is "one x265 run per 1-s chunk" a fair stand-in for a live 1-s-GOP encoder?

    python scripts/real/gop_harness_check.py --crf 26 --videos Rig_far_view Plant_gate
        > results/real/long_gop_harness_check_crf26.txt

Why: the 1-s arm of the long-GOP study (video_job.py) restarts x265 for every 1-s chunk,
while a camera runs ONE encoder that sends a keyframe every second. A restarted encoder
loses its rate-control history and look-ahead at each chunk end, so its bytes could be
lower or higher than the live encoder's. If they were HIGHER, the 10-s arm's saving
would be partly an artefact of the harness. This codes every 10-s span [15+300j,
315+300j) that holds a sampled frame three ways, with the same 1-s ROI pieces (d6-b6):
  sep1s   ten separate 1-s runs (the harness's 1-s arm)
  cont1s  one run, keyint 30 (a live 1-s-GOP encoder)
  cont10s one run, keyint 300 (the 10-s arm)
and prints total bytes and mean PSNR at the sampled frames. Spans under 2 s (the
[0, 15) opener and short tails) are skipped. Bytes only: no detector, nothing saved.
"""
import argparse
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts" / "codecs"), str(ROOT)]
from common import load_manifest                                   # noqa: E402
from quality import psnr                                            # noqa: E402
from video_chunks import (chunk_index, decode_chunk, encode_chunk,  # noqa: E402
                          read_chunks, video_plan)
from video_job import OFFSET, segments_of                           # noqa: E402
from video_roi import chunk_boxes                                   # noqa: E402
from videos import video_paths                                      # noqa: E402

ARMS = ("sep1s", "cont1s", "cont10s")


def code_span(frames, segs, keep, crf, threads):
    """{arm: (bytes, decoded sampled frames)} of one 10-s span."""
    h, w = frames[0].shape[:2]
    out, sep, dec, at = {}, 0, [], 0
    for n, roi in segs:                    # the harness: a fresh encoder per 1-s piece
        bits, _ = encode_chunk(frames[at:at + n], crf, "medium", [(n, roi)], 30, threads)
        sep += len(bits)
        dec.append(decode_chunk(bits, w, h)[0])
        at += n
    out["sep1s"] = (sep, np.concatenate(dec)[keep])
    for arm, gop in (("cont1s", 30), ("cont10s", 300)):
        bits, _ = encode_chunk(frames, crf, "medium", segs, gop, threads)
        out[arm] = (len(bits), decode_chunk(bits, w, h, keep)[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crf", type=int, required=True)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    rows, _ = load_manifest(ROOT / "data/real/manifest.json")
    boxes = chunk_boxes(ROOT / "data/real/chunks/manifest.json",
                        ROOT / "data/real/chunks/boxes_yolo26s_640.json",
                        ["tiny", "small", "medium"], 8.0)
    total, ps = dict.fromkeys(ARMS, 0), {k: [] for k in ARMS}
    for name, path in video_paths():
        if name not in a.videos:
            continue
        by = {}
        for r in (r for r in rows if r["video"] == name):
            by.setdefault(chunk_index(r["frame"], 300, OFFSET), []).append(r)
        for k, start, frames in read_chunks(path, video_plan(path, 300, OFFSET)):
            if k not in by or len(frames) < 60:
                continue
            keep = [r["frame"] - start for r in by[k]]
            segs = segments_of(name, start, start + len(frames), boxes, by[k][0], (6, 6))
            for arm, (n, dec) in code_span(frames, segs, keep, a.crf, a.threads).items():
                total[arm] += n
                ps[arm] += [psnr(frames[i], d) for i, d in zip(keep, dec)]
        print(name, total, flush=True)
    print(f"crf {a.crf}, {len(ps['sep1s'])} sampled frames: bytes cont1s/sep1s "
          f"{total['cont1s'] / total['sep1s']:.3f}, cont10s/sep1s "
          f"{total['cont10s'] / total['sep1s']:.3f}, cont10s/cont1s "
          f"{total['cont10s'] / total['cont1s']:.3f}")
    print("mean PSNR at sampled frames (dB): " + ", ".join(
        f"{arm} {statistics.mean(v):.3f}" for arm, v in ps.items()))


if __name__ == "__main__":
    main()
