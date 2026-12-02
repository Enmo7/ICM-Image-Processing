"""q3 review: frame alignment of the q3 arms' judged frames (align_check.py on q3 streams).

    .venv/Scripts/python scripts/w2/q3_align.py [--codec w2_q3A] [--cq 26] [--videos ...]

Why: the q3 BD-rates compare arm frame n with plain frame n against labels made on
source frame n. q1 checked that pairing for its plain and ROI streams
(results/w2/align_check*.txt), but the q3 streams are new files from a new process
(edge.offline --multi with the 1280-px detector), so the check is repeated on them,
not assumed. Same test as align_check.py (whose helpers it imports): mean PSNR of
decoded frame n against source frame n must beat decoded frames n - 1 and n + 1, inside
the kept area (keep >= 0.5 of the ARM'S OWN cached boxes of frame n), because the blurred
background flattens a whole-frame PSNR.
Output: results/w2/q3_align_<codec>.txt (q1's align_check files are never touched).
"""
import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from align_check import psnr, shifted
from decoded import extract
from keep_cover import keep_map                     # sets sys.path too
from q3_arms import Q3, arm_dir, q3_hevc
from sources import ALIASES, DATA, RESULTS


def kept(dets, frame, w, h):
    """Pixel mask keep >= 0.5 of the arm's newest boxes <= frame (8-px cells)."""
    k = max(int(f) for f in dets if int(f) <= frame)
    grid = keep_map([b[:4] for b in dets[str(k)]], w, h) >= 0.5
    return np.repeat(np.repeat(grid, 8, 0), 8, 1)[:h, :w]


def check(alias, codec, cq):
    """One video: mean PSNR of decoded n - 1, n, n + 1 vs source n, and the verdict."""
    rows = json.loads((DATA / "manifest.json").read_text())
    mine = {r["frame"]: r for r in rows if r["video"] == alias}
    n, fps = mine[0]["coded_frames"], mine[0]["fps"]
    hevc = q3_hevc(alias, codec, cq)
    dets = json.loads((arm_dir(alias, codec) / "boxes.json").read_text())
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        same = extract(hevc, n, fps, tmp, alias)
        nb = {o: shifted(hevc, fps, Path(tmp), alias, o) for o in (-1, 1)}
        p = {-1: [], 0: [], 1: []}
        for i, path in same.items():
            ref = cv2.imread(str(DATA / mine[i]["file"]))
            mk = kept(dets, i, *ref.shape[1::-1])
            if i in nb[-1] and i in nb[1] and mk.any():
                p[0].append(psnr(cv2.imread(str(path)), ref, mk))
                for o in (-1, 1):
                    p[o].append(psnr(cv2.imread(str(nb[o][i])), ref, mk))
    m = {o: float(np.mean(v)) for o, v in p.items()}
    line = (f"  {alias:16s} {len(p[0]):6d} {m[-1]:8.2f} {m[0]:8.2f} {m[1]:8.2f}  "
            + ("aligned" if m[0] > max(m[-1], m[1]) else "SUSPECT"))
    print(line, flush=True)
    return line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codec", default="w2_q3A", choices=list(Q3))
    ap.add_argument("--cq", type=int, default=26)
    ap.add_argument("--videos", nargs="+", default=ALIASES)
    ap.add_argument("--workers", type=int, default=3)   # 30 at once ran out of host RAM
    a = ap.parse_args()
    lines = [f"Alignment: mean PSNR (dB) inside the keep map of decoded {a.codec} CQ {a.cq} "
             "vs the source frame n", f"  {'video':16s} {'frames':>6s} {'n - 1':>8s} "
             f"{'same n':>8s} {'n + 1':>8s}  verdict"]
    # processes, not threads: the PSNR loop is GIL-bound (threads were ~10x slower)
    with ProcessPoolExecutor(a.workers) as pool:
        n = len(a.videos)
        lines += list(pool.map(check, a.videos, [a.codec] * n, [a.cq] * n))
    (RESULTS / f"q3_align_{a.codec}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
