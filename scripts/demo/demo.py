"""Live demo (under 5 minutes): one image, three versions, boxes drawn, sizes printed.

    python scripts/demo/demo.py photo.jpg --detector yolo11m.pt [--tau 0.9] [--fixed 3]
        [--out demo.png]

Panels: the original with the detector's boxes; the fixed level --fixed; the
detector-checked level (lowest level whose boxes agree with the original's >= tau).
Under each: bytes, bpp, and how many confident boxes the detector found. The output
image holds the input photo, so it is written next to the run, never committed.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from icm.machine_codec import MachineCodec          # noqa: E402

CONF = 0.25                                         # boxes drawn = boxes the score uses


def draw(img, dets, title):
    out = img.copy()
    for d in dets:
        if d["score"] < CONF:
            continue
        x, y, w, h = (int(v) for v in d["bbox"])
        small = w * h < 32 * 32
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255) if small else (0, 200, 0), 2)
    bar = np.full((44, out.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (8, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    return np.vstack([out, bar])


def count(dets):
    return sum(d["score"] >= CONF for d in dets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--detector", required=True)
    ap.add_argument("--tau", type=float, default=0.9)
    ap.add_argument("--fixed", type=int, default=3)
    ap.add_argument("--weights", default="weights/codec")
    ap.add_argument("--out", default="demo.png")
    a = ap.parse_args()
    codec = MachineCodec(a.weights, detector=a.detector)
    img = cv2.imread(a.image)
    px = img.shape[0] * img.shape[1]
    ref = codec.detect(img)
    panels = [draw(img, ref, f"original: {count(ref)} boxes")]

    fixed = codec.encode(img, a.fixed)
    dec = codec.decode(fixed)
    d = codec.detect(dec)
    panels.append(draw(dec, d, f"fixed q{a.fixed}: {len(fixed)} B, "
                               f"{8 * len(fixed) / px:.3f} bpp, {count(d)} boxes"))
    data, info = codec.encode_adaptive(img, a.tau)
    dec = codec.decode(data)
    d = codec.detect(dec)
    panels.append(draw(dec, d, f"checked (q{info['level']}): {len(data)} B, "
                               f"{8 * len(data) / px:.3f} bpp, {count(d)} boxes"))
    cv2.imwrite(a.out, np.hstack(panels))
    print(f"original boxes {count(ref)}; agreement per level {info['agreement']}")
    print(f"fixed q{a.fixed}: {len(fixed)} bytes | checked q{info['level']}: "
          f"{len(data)} bytes ({100 * (1 - len(data) / len(fixed)):+.0f}% saved) -> {a.out}")


if __name__ == "__main__":
    main()
