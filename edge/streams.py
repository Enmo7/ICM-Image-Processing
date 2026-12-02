"""One stream of a multi-stream run: the single-stream pipeline (run.py), minus the
detector, which is shared (batchdetect.py), plus reconnect (resilient.py).

Per stream: ffmpeg NVDEC decoder -> DropQueue -> this thread (offer the frame to the
shared detector, keep map from the newest boxes, GPU smoothing, write) -> its own
hevc_nvenc segment encoder -> SegmentWatcher sidecars in out/<sid>/. Fail open exactly
as run.py: unknown or stale boxes -> the frame goes out sharp and is counted. A quiet
input never ends the loop: resilient.py decides (a camera down for minutes is a gap).
"""
import contextlib
import threading
import time
from pathlib import Path

import numpy as np

from edge import boxes as bx
from edge.camera import is_live, mask
from edge.cli import run_settings
from edge.clipcut import prepare
from edge.dropqueue import DropQueue
from edge.encode import encoder_cmd, start_encoder
from edge.ingest import probe
from edge.resilient import ResilientIngest
from edge.segments import SegmentWatcher
from edge.smooth import Smoother
from edge.smooth420 import Smoother420, to_bgr
from edge.streamio import duration_s, frame_shape, resume_cmd, write_all


class Stream(threading.Thread):
    def __init__(self, sid, source, a, view, weights_name, start_s=0.0):
        super().__init__(daemon=True, name=f"stream-{sid}")
        self.sid, self.a, self.view, self.live = sid, a, view, is_live(source)
        source, self.redact = prepare(source, sid, a)    # clipcut: --clip-s, alias only
        self.w, self.h, self.fps = probe(source)
        (out := Path(a.out) / a.name / sid).mkdir(parents=True, exist_ok=True)
        self.out, self.settings = out, run_settings(
            a, self.redact(source), self.w, self.h, self.fps, weights_name,
            f"shared batch every {a.detect_s} s")
        self.settings.update(pix_fmt=a.pix_fmt, start_s=start_s, clip_s=a.clip_s)
        yuv = a.pix_fmt == "yuv420p"
        smoother = Smoother420 if yuv else Smoother    # --no-roi (plain): none, no CUDA
        self.smooth = None if a.no_roi else smoother(self.w, self.h, down=a.down)
        view.convert = to_bgr if yuv else view.convert          # the detector wants BGR
        self.shape = frame_shape(a.pix_fmt, self.w, self.h)
        self.q = DropQueue(max(1, round(self.fps * a.queue_s)))
        make = resume_cmd(source, not a.no_hwaccel, a.loop, self.fps, duration_s(source),
                          a.pix_fmt, start_s, self.out / "input.ffconcat")
        self.ing = ResilientIngest(make, self.shape, self.q, self.live,
                                   stall_s=a.stall_s, reconnect_files=a.reconnect_files)
        self.pushed_at, self.seqs, self.unsmoothed, self.ended = [], [], 0, None
        self.stage_ms = []                 # per frame (smooth, encoder write), seconds

    def warm_up(self):
        """First CUDA call costs seconds; done before the input starts, like run.py."""
        if self.smooth:
            blank, box = np.zeros(self.shape, np.uint8), (0, 0, self.w / 4, self.h / 4)
            self.smooth(blank, bx.keep_map([box], self.w, self.h))

    def run(self):
        a, max_age = self.a, self.a.max_age_s * self.fps
        enc, log = start_encoder(encoder_cmd(self.w, self.h, self.fps, self.out, a.cq,
                                             a.gop_s, a.seg_s, a.seg_format, a.pix_fmt),
                                 self.out / "encoder.log")
        self.watch = SegmentWatcher(enc.stdout, self.out, self.fps, self.settings,
                                    self.pushed_at, self.view.log, self.ing.gaps, self.seqs)
        self.watch.start(), self.ing.start()
        self.t0 = time.perf_counter()
        try:
            while (item := self.q.get(timeout=1.0)) is not None or not self.q.closed:
                if item is None:                   # quiet input: resilient.py decides
                    continue
                i, frame = len(self.seqs), item[2]
                self.view.offer(i, frame)
                people = self.view.boxes_for(i, max_age)    # None: unknown -> sharp
                self.unsmoothed += people is None and not a.no_roi
                t1 = time.perf_counter()
                if people is not None and not a.no_roi:
                    frame = self.smooth(frame, bx.keep_map([p[:4] for p in people],
                                                           self.w, self.h, **a.box_args))
                t2 = time.perf_counter()
                write_all(enc.stdin, frame)          # blocks while NVENC is behind
                self.pushed_at.append(t3 := time.perf_counter())
                self.stage_ms.append((t2 - t1, t3 - t2))     # where a slow loop waits
                self.seqs.append(item[0])
            self.ended = self.ing.ended
        except OSError as e:                       # BrokenPipeError: the encoder died
            self.ended = mask(f"encoder died: {type(e).__name__}")
        finally:
            self.ing.stop()
            with contextlib.suppress(OSError):     # a dead encoder must not hide run.json
                enc.stdin.close()
            enc.wait()
            self.watch.join(timeout=10)
            log.close()
            self.wall = time.perf_counter() - self.t0

    def stop(self):
        self.ing.stop()
