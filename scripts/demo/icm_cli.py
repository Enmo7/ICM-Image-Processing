"""Command line for the production codec: compress to .icm and back.

    python scripts/demo/icm_cli.py encode photo.jpg out.icm --tau 0.9 --detector yolo11m.pt
    python scripts/demo/icm_cli.py encode photo.jpg out.icm --quality 3
    python scripts/demo/icm_cli.py decode out.icm restored.png

--tau: detector-checked level (the method of scripts/adaptive/); --quality: fixed level.
Checkpoints: weights/codec/cheng2020_task_g00_q<k>.pth (scripts/demo/export_weights.py).
Prints the level, the size and bits per pixel, so the saving is visible at once.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from icm.machine_codec import MachineCodec          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    enc = sub.add_parser("encode")
    enc.add_argument("image")
    enc.add_argument("out")
    how = enc.add_mutually_exclusive_group(required=True)
    how.add_argument("--quality", type=int, choices=range(1, 7))
    how.add_argument("--tau", type=float)
    enc.add_argument("--criterion", default="small", choices=["all", "small"])
    enc.add_argument("--detector", default=None, help="frozen detector weights (.pt)")
    dec = sub.add_parser("decode")
    dec.add_argument("icm")
    dec.add_argument("out")
    for p in (enc, dec):
        p.add_argument("--weights", default="weights/codec")
        p.add_argument("--model", default="cheng2020_task_g00")
    a = ap.parse_args()
    codec = MachineCodec(a.weights, a.model, detector=getattr(a, "detector", None))

    if a.cmd == "decode":
        cv2.imwrite(a.out, codec.decode(Path(a.icm).read_bytes()))
        print(f"decoded -> {a.out}")
        return
    img = cv2.imdecode(np.fromfile(a.image, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read image {a.image}")
    if a.quality:
        data, level = codec.encode(img, a.quality), a.quality
    else:
        data, info = codec.encode_adaptive(img, a.tau, a.criterion)
        level = info["level"]
        print("agreement per level tried:",
              {q: round(s, 3) for q, s in info["agreement"].items()})
    Path(a.out).write_bytes(data)
    bpp = 8 * len(data) / (img.shape[0] * img.shape[1])
    print(f"level {level}: {len(data)} bytes, {bpp:.4f} bpp -> {a.out}")


if __name__ == "__main__":
    main()
