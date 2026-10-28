"""Cut the real videos into reference frames (lossless PNG) plus a manifest.

    .venv\\Scripts\\python scripts/real/extract_frames.py --fps 1 --segment 10
        [--source "D:\\videos"] [--out data/real]

Choices, and why:
- 1 frame per second: neighbouring frames 33 ms apart are near-identical and add cost,
  not information. 1 fps keeps the motion variety of each clip.
- PNG: lossless, so the only compression in the reference is WhatsApp's own.
- group = (video, N-second segment): the bootstrap resamples whole segments, because
  frames within a few seconds share content (see icm/bootstrap.py).
- Frames are read sequentially and skipped, not seeked: seeking an H.264 file lands on
  the nearest keyframe, so frame indices (and the groups) would be inexact.
- Manifest paths are POSIX ("frames/x/x_000001.png") so the file works on any OS.
Output: <out>/frames/<video>/<video>_<frame>.png and <out>/manifest.json
"""
import argparse
import json
from pathlib import Path

import cv2

from icm.layout import posix
from videos import video_paths


def extract(name, path, out, fps_out, segment_s):
    """Save every (native_fps / fps_out)-th frame of one video; return manifest rows."""
    cap = cv2.VideoCapture(str(path))
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0          # some phone files report 0
    stride = max(1, round(native / fps_out))
    folder = out / "frames" / name
    folder.mkdir(parents=True, exist_ok=True)
    rows, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            file = folder / f"{name}_{idx:06d}.png"
            cv2.imwrite(str(file), frame)
            t = idx / native
            rows.append({"video": name, "frame": idx, "time_s": round(t, 3),
                         "group": f"{name}#{int(t // segment_s)}",
                         "file": posix(file.relative_to(out)),
                         "width": frame.shape[1], "height": frame.shape[0]})
        idx += 1
    cap.release()
    print(f"{name}: {idx} frames at {native:.1f} fps -> {len(rows)} kept")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=float, default=1.0, help="frames kept per second")
    ap.add_argument("--segment", type=float, default=10.0, help="bootstrap group, s")
    ap.add_argument("--source", default=None, help="folder of the videos")
    ap.add_argument("--out", default="data/real")
    args = ap.parse_args()
    out = Path(args.out)
    rows = []
    for name, path in video_paths(args.source):
        rows += extract(name, path, out, args.fps, args.segment)
    for i, r in enumerate(rows, start=1):              # COCO image ids start at 1
        r["id"] = i
    (out / "manifest.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} frames, {len({r['group'] for r in rows})} groups -> {out}")


if __name__ == "__main__":
    main()
