"""Detect: YOLO persons (class 0) on every Nth frame, fp16, 640 px; boxes held between.

Every Nth: the encoder needs WHERE people are, not a track; one detection per 0.5 s
cuts GPU work ~15x, so several streams can share the card, and the margin in boxes.py
covers the motion in between. conf 0.25 leans to recall: a missed person is blurred, a
false one only costs bits. Light weights are preferred: weights/yolo26s.pt (official
public weights, fetched in week 2) is picked first, YOLO11m is the last fallback.
"""
import threading
import time
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = [ROOT / "weights" / "yolo26s.pt", ROOT / "weights" / "yolo11s.pt",
              Path.home() / "AppData/Roaming/Ultralytics/yolo26s.pt",
              Path.home() / "AppData/Roaming/Ultralytics/yolo11s.pt",
              Path("F:/New Try Uniface/yolo11m.pt")]


def pick_weights(candidates=CANDIDATES):
    """First existing file of the preference list."""
    for p in filter(lambda c: Path(c).is_file(), candidates):
        return Path(p)
    raise FileNotFoundError("no YOLO weights found: " + ", ".join(map(str, candidates)))


def every_n(fps, period_s):
    """Detection interval in frames: one detection per period_s, at least every frame."""
    return max(1, round(fps * period_s))


class Detector(threading.Thread):
    """On its own thread so the frame loop never waits (inside the loop, detections hit
    486 ms under the other program's GPU load and 51 frames dropped). offer() never
    blocks; boxes_for() gives the newest boxes, or None when they cannot be trusted."""

    def __init__(self, weights, every, imgsz=640, conf=0.25):
        super().__init__(daemon=True)
        self.model = YOLO(str(weights))
        self.every, self.imgsz, self.conf = every, imgsz, conf
        self.latest = None       # (output index, boxes) of the newest good detection
        self.latency_ms = []     # wall time of each detection call (GPU synced)
        self.log = []            # [(output frame index detected on, boxes)] for sidecars
        self.errors = []         # failed detections (e.g. CUDA OOM on the shared card)
        self.skipped = 0         # offers replaced before the detector got to them
        self._slot, self._done = None, False
        self._cv = threading.Condition()

    @torch.inference_mode()
    def detect(self, frame):
        """Person boxes [(x1, y1, x2, y2, conf), ...] on one BGR frame."""
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, classes=[0],
                               quantize=16, device=0, verbose=False)[0]
        xyxy = r.boxes.xyxy.float().cpu().numpy()      # .cpu() syncs the GPU
        conf = r.boxes.conf.float().cpu().numpy()
        return [(*map(float, b), float(c)) for b, c in zip(xyxy, conf)]

    def offer(self, index, frame):
        """Hand frame `index` to the detector if it is a detection frame; never waits."""
        if index % self.every:
            return
        with self._cv:
            self.skipped += self._slot is not None
            self._slot = (index, frame)
            self._cv.notify()

    def boxes_for(self, index, max_age):
        """Boxes to protect at output frame `index`, or None = unknown: no detection
        yet, the last one failed, or it is over max_age frames old (detector hung). The
        caller then must NOT smooth (fail open): a sharp frame only costs bits; a worker
        blurred because the detector died silently (the old code kept stale boxes
        forever if the thread raised) is the error to avoid."""
        latest = self.latest                     # one read: index and boxes agree
        return None if latest is None or index - latest[0] > max_age else latest[1]

    def run(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._slot is not None or self._done)
                if self._slot is None:
                    return
                (index, frame), self._slot = self._slot, None
            t0 = time.perf_counter()
            try:
                boxes = self.detect(frame)
            except Exception as e:               # keep the thread alive, report it
                self.errors.append((index, f"{type(e).__name__}: {e}"[:300]))
                self.latest = None
                continue
            self.latency_ms.append((time.perf_counter() - t0) * 1000)
            self.log.append((index, boxes))
            self.latest = (index, boxes)         # one reference swap: atomic for readers

    def stop(self):
        with self._cv:
            self._done = True
            self._cv.notify()
