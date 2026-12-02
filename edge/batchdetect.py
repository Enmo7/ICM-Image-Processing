"""One detector thread for K streams: each period, ONE batched call on the newest frame
of every stream.

Why shared and batched: K YOLO threads would hold K copies of the weights (VRAM on a
shared card) and contend for the GPU; one batch of K frames costs less than K calls.
Why a wall-clock tick, not "every Nth frame": streams start at different moments and
run at 22-30 fps, so their frame counters never line up; a tick gives every stream one
detection per period whatever its rate.

Each stream sees a StreamView with the same interface as detect.Detector (offer,
boxes_for, log, errors, latency_ms, skipped), so the per-stream loop and the segment
watcher are unchanged. Fail open exactly as the single-stream run: boxes_for() returns
None (frame sent sharp) before the first detection, after a failed batch, and when the
newest boxes are older than max_age frames (detector hung or overloaded).
"""
import threading
import time

import torch
from ultralytics import YOLO


class StreamView:
    def __init__(self, sid):
        # latest: (output index, boxes) of the newest good detection; latency_ms: each
        # batch it was in; log: [(index, boxes)] for sidecars; errors: failed batches;
        self.sid, self.latest, self.latency_ms, self.log, self.errors = sid, None, [], [], []
        self.skipped, self._slot, self._lock = 0, None, threading.Lock()   # skipped: always 0
        self.convert = lambda frame: frame       # e.g. I420 -> BGR, run only when taken

    def offer(self, index, frame):            # newest frame wins; never waits
        with self._lock:
            self._slot = (index, frame)

    def take(self):
        with self._lock:
            slot, self._slot = self._slot, None
        return slot

    def boxes_for(self, index, max_age):
        latest = self.latest                         # one read: index and boxes agree
        return None if latest is None or index - latest[0] > max_age else latest[1]


class SharedDetector(threading.Thread):
    """predict(frames) -> [[(x1, y1, x2, y2, conf), ...] per frame]; YOLO by default."""

    def __init__(self, weights, period_s=0.5, imgsz=640, conf=0.25, predict=None):
        super().__init__(daemon=True)
        self.period, self.imgsz, self.conf = period_s, imgsz, conf
        self.model = None if predict else YOLO(str(weights))
        self.predict = predict or self._yolo
        self.views, self.batch_ms, self.batch_sizes, self.overruns = [], [], [], 0
        self._halt = threading.Event()

    def add_stream(self, sid):
        return self.views.append(view := StreamView(sid)) or view

    @torch.inference_mode()
    def _yolo(self, frames):
        rs = self.model.predict(frames, imgsz=self.imgsz, conf=self.conf, classes=[0],
                                quantize=16, device=0, verbose=False)
        return [[(*map(float, b), float(c)) for b, c in      # .cpu() syncs the GPU
                 zip(r.boxes.xyxy.float().cpu().numpy(), r.boxes.conf.float().cpu().numpy())]
                for r in rs]

    def tick(self):
        """One batch over every stream that has a new frame; returns the batch size."""
        batch = [(v, s) for v in self.views if (s := v.take()) is not None]
        if not batch:
            return 0
        t0 = time.perf_counter()
        try:
            out = self.predict([v.convert(s[1]) for v, s in batch])
        except Exception as e:                       # e.g. CUDA OOM on the shared card
            for v, (i, _) in batch:
                v.errors.append((i, f"{type(e).__name__}: {e}"[:300]))
                v.latest = None                      # fail open: next frames go sharp
            return len(batch)
        ms = (time.perf_counter() - t0) * 1000
        self.batch_ms.append(ms)
        self.batch_sizes.append(len(batch))
        for (v, (i, _)), boxes in zip(batch, out):
            v.latency_ms.append(ms)
            v.log.append((i, boxes))
            v.latest = (i, boxes)                    # one reference swap: atomic
        return len(batch)

    def run(self):
        """Tick every period; a batch that overruns the period is counted, not queued."""
        due = time.perf_counter()
        while not self._halt.wait(max(0.0, due - time.perf_counter())):
            self.tick()
            due += self.period
            if (late := time.perf_counter() - due) > 0:
                self.overruns += int(late // self.period) + 1
                due = time.perf_counter()

    def stop(self):
        self._halt.set()
