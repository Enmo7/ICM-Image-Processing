"""q3 report-only: encoder-detector cost at imgsz 1280, batched 1 / 2 / 4 frames.

    .venv/Scripts/python scripts/w2/q3_latency.py [--calls 200]

rules/video_w2_q3.yaml report_only "detector cost: batched yolo26s/yolo11s latency at
imgsz 1280 (p50/p95 per frame)". The call is the live one (edge/batchdetect.py
SharedDetector._yolo: Ultralytics predict, fp16, persons, conf 0.25, boxes to the CPU,
which syncs the GPU), timed by wall clock around the whole call (letterbox, inference,
NMS / top-k, copy back). Frames: sampled source frames of q1 (data/w2/frames), both
sizes the edge sees (2592x1520 Hikvision, 1920x1080 public), drawn round-robin.
per frame = call time / batch. 20 warm-up calls are discarded. The card is SHARED with
the user's running program during the measurement (stated in the output); real-time
feasibility is decided by the timing run, not here.
Output: results/w2/q3_latency.json and .txt.
"""
import argparse
import json
import time

import cv2
import numpy as np
import psutil
import torch
from ultralytics import YOLO

from q3_arms import W11S, W26S
from sources import DATA, RESULTS


def frames():
    man = json.loads((DATA / "manifest.json").read_text())
    pick = [m for m in man if m["video"] == "hik_sos2"][:8] + \
        [m for m in man if m["video"] == "pub_bkk19"][:8]
    return [cv2.imread(str(DATA / m["file"])) for m in pick]


@torch.inference_mode()
def bench(model, imgs, batch, calls, warm=20):
    ms = []
    for k in range(warm + calls):
        sel = [imgs[(k * batch + j) % len(imgs)] for j in range(batch)]
        t0 = time.perf_counter()
        rs = model.predict(sel, imgsz=1280, conf=0.25, classes=[0], quantize=16,
                           device=0, verbose=False)
        [r.boxes.xyxy.float().cpu().numpy() for r in rs]      # sync, as the live call
        if k >= warm:
            ms.append((time.perf_counter() - t0) * 1000 / batch)
    return {"p50_ms_per_frame": float(np.percentile(ms, 50)),
            "p95_ms_per_frame": float(np.percentile(ms, 95)), "calls": calls}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=200)
    a = ap.parse_args()
    imgs, out = frames(), {"gpu": torch.cuda.get_device_name(0), "imgsz": 1280,
                           "note": "card shared with the user's running program",
                           "cpu_percent_before": psutil.cpu_percent(1.0)}   # other load
    lines = [f"encoder detector at imgsz 1280, fp16, {out['gpu']} (shared), per frame; "
             f"CPU {out['cpu_percent_before']:.0f} % busy just before:"]
    for w in (W26S, W11S):
        model = YOLO(str(w))
        for b in (1, 2, 4):
            r = bench(model, imgs, b, a.calls)
            out[f"{w.stem}_batch{b}"] = r
            lines.append(f"  {w.stem} batch {b}: p50 {r['p50_ms_per_frame']:.1f} ms, "
                         f"p95 {r['p95_ms_per_frame']:.1f} ms ({a.calls} calls)")
            print(lines[-1], flush=True)
        del model
        torch.cuda.empty_cache()
    (RESULTS / "q3_latency.json").write_text(json.dumps(out, indent=1))
    (RESULTS / "q3_latency.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
