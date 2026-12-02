"""Frame-alignment check of the judged frames: is arm frame n really source frame n?

    .venv/Scripts/python scripts/w2/align_check.py [--mode plain|roi] [--cq 26]
        [--videos pub_bkk11 hik_exit ...]

Week 1's review found Matroska joins that duplicated frames, which shifts every later
frame by one without any error. Here the arms are raw streams decoded with the select
filter (decoded.py). Check: PSNR of the decoded sampled frame n against the reference
(source) frame n must be above the PSNR of the decoded frames n - 1 AND n + 1 against
the same reference. A lag (arm n = source n - 1) makes "n + 1" win; a lead (arm n =
source n + 1, e.g. a dropped first frame plus a duplicated last one, which keeps the
frame count) makes "n - 1" win. Both directions are tested (the first version tested
n + 1 only, and only on the plain arm).
The ROI arm is checked too: it went through the smoothing loop. Its background is
blurred, which flattens a whole-frame PSNR, so for --mode roi the PSNR is taken inside
the kept area only (keep >= 0.5, the keep map of the cached encoder boxes of frame n).
Output: results/w2/align_check[_<mode>].txt (mean PSNR per video, the three pairings).
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from decoded import FFMPEG, extract
from sampling import stride
from keep_cover import keep_map                     # sets sys.path too
from sources import ALIASES, DATA, ENC, RESULTS, hevc_path


def psnr(a, b, mask=None):
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    mse = np.mean(d if mask is None else d[mask])
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def kept(alias, frame, w, h):
    """Pixel mask keep >= 0.5 of the encoder's newest boxes <= frame (8-px cells)."""
    dets = json.loads((ENC / alias / "boxes_yolo26s.json").read_text())
    k = max(int(f) for f in dets if int(f) <= frame)
    grid = keep_map([b[:4] for b in dets[str(k)]], w, h) >= 0.5
    return np.repeat(np.repeat(grid, 8, 0), 8, 1)[:h, :w]


def shifted(hevc, fps, out_dir, alias, off):
    """Decoded frames n + off (off = +1 or -1) for every sampled n, as {n: path}."""
    step = stride(fps)
    r = off % step                      # decoded positions k*step + r
    tag = "p" if off > 0 else "m"
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                    "-f", "hevc", "-i", str(hevc),
                    "-vf", f"select='eq(mod(n\\,{step})\\,{r})'",
                    "-fps_mode", "passthrough", "-start_number", "0",
                    str(out_dir / f"{alias}_{tag}_%06d.png")], check=True)
    got = sorted(out_dir.glob(f"{alias}_{tag}_*.png"))
    # position k*step + r is frame n + off for n = k*step + r - off
    return {k * step + r - off: p for k, p in enumerate(got)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", default=ALIASES)
    ap.add_argument("--mode", default="plain", choices=["plain", "roi"])
    ap.add_argument("--cq", type=int, default=26)
    a = ap.parse_args()
    rows = json.loads((DATA / "manifest.json").read_text())
    lines = [f"Alignment: mean PSNR (dB) of decoded {a.mode} CQ {a.cq} vs the reference "
             "frame n", f"  {'video':16s} {'frames':>6s} {'n - 1':>8s} {'same n':>8s} "
             f"{'n + 1':>8s}  verdict"]
    for alias in a.videos:
        mine = {r["frame"]: r for r in rows if r["video"] == alias}
        n, fps = mine[0]["coded_frames"], mine[0]["fps"]
        hevc = hevc_path(alias, a.mode, a.cq)
        with tempfile.TemporaryDirectory(dir=DATA) as tmp:
            same = extract(hevc, n, fps, tmp, alias)
            nb = {o: shifted(hevc, fps, Path(tmp), alias, o) for o in (-1, 1)}
            p = {-1: [], 0: [], 1: []}
            for i, path in same.items():
                ref = cv2.imread(str(DATA / mine[i]["file"]))
                mk = kept(alias, i, *ref.shape[1::-1]) if a.mode == "roi" else None
                if i in nb[-1] and i in nb[1] and (mk is None or mk.any()):
                    p[0].append(psnr(cv2.imread(str(path)), ref, mk))
                    for o in (-1, 1):
                        p[o].append(psnr(cv2.imread(str(nb[o][i])), ref, mk))
        m = {o: float(np.mean(v)) for o, v in p.items()}
        ok = m[0] > max(m[-1], m[1])
        lines.append(f"  {alias:16s} {len(p[0]):6d} {m[-1]:8.2f} {m[0]:8.2f} {m[1]:8.2f}"
                     f"  {'aligned' if ok else 'SUSPECT'}")
        print(lines[-1], flush=True)
    name = "align_check.txt" if a.mode == "plain" else f"align_check_{a.mode}.txt"
    (RESULTS / name).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
