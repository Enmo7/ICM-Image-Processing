"""The first frame of every one-second chunk, for the light detector at the encoder.

    python scripts/real/chunk_frames.py --manifest data/real/manifest.json
        --out data/real/chunks [--source "D:\\videos"]

A real encoder can only look at the frames it has, so the boxes of a chunk come from
that chunk's first frame. This writes those frames and a manifest of them, which
scripts/make_pseudo_gt.py then turns into a box file with the light detector. Keeping
this as files means detection runs once, not once per codec setting.

Output (local only, these frames show employees):
    <out>/frames/<video>_<frame>.png  and  <out>/manifest.json
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codecs"))
from video_chunks import plan_chunks                      # noqa: E402

from icm.layout import posix                              # noqa: E402
from videos import video_paths                            # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="data/real/chunks")
    ap.add_argument("--source", default=None, help="folder of the videos")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    rows = []
    wanted = {r["video"] for r in json.loads(Path(a.manifest).read_text())}
    for name, path in video_paths(a.source):
        if name not in wanted:
            continue
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        starts = {s for s, _ in plan_chunks(n)}
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx in starts:
                file = out / "frames" / f"{name}_{idx:06d}.png"
                cv2.imwrite(str(file), frame)
                rows.append({"id": len(rows) + 1, "video": name, "frame": idx,
                             "group": name, "file": posix(file.relative_to(out)),
                             "width": frame.shape[1], "height": frame.shape[0]})
            idx += 1
        cap.release()
    (out / "manifest.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} chunk starts -> {out}")


if __name__ == "__main__":
    main()
