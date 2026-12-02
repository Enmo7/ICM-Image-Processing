"""One stream of the plain profile (--no-roi) of a multi-stream run: one ffmpeg process
(plainproc.py) per attempt, sidecars by segments.SegmentWatcher, stats in plainstats.py.
Restarts follow reconnect.decide (live: forever; file: at its end unless --reconnect-
files); each attempt continues the segment numbering with its own SourceClock; one outage
= one gap. Silent for --stall-s -> killed. Stop = 'q' on stdin (flushes the last segment)."""
import subprocess
import threading
import time
from pathlib import Path

from edge.camera import is_live
from edge.cli import run_settings
from edge.clipcut import prepare
from edge.encode import encoder_cmd
from edge.ingest import probe
from edge.plainproc import PlainWatcher, Progress, SourceClock, plain_cmd
from edge.reconnect import Backoff, decide, healthy, note_loss
from edge.streamio import duration_s, resume_cmd


class PlainStream(threading.Thread):
    def __init__(self, sid, source, a, start_s=0.0):
        super().__init__(daemon=True, name=f"plain-{sid}")
        self.sid, self.a, self.live = sid, a, is_live(source)
        source, self.redact = prepare(source, sid, a)    # clipcut: --clip-s, alias only
        self.w, self.h, self.fps = probe(source)
        self.out = Path(a.out) / a.name / sid
        self.out.mkdir(parents=True, exist_ok=True)
        self.settings = run_settings(a, self.redact(source), self.w, self.h, self.fps,
                                     "none", "no detector (plain)")
        self.settings.update(start_s=start_s, clip_s=a.clip_s, path="one ffmpeg process")
        self.make = resume_cmd(source, not a.no_hwaccel, a.loop, self.fps,
                               duration_s(source), "yuv420p", start_s,
                               self.out / "input.ffconcat")
        self.enc = encoder_cmd(self.w, self.h, self.fps, self.out, a.cq, a.gop_s, a.seg_s,
                               a.seg_format, "yuv420p")
        self.segments, self.latency, self.gaps, self.lags = [], [], [], []
        self.frames, self.reconnects, self.ended, self.errors = 0, 0, None, ""
        self.ff = {"drop_frames": 0, "dup_frames": 0}    # summed over attempts
        self.proc, self._stop, self.t_first, self.t_last = None, threading.Event(), None, None
        self.warm_up = lambda: None         # nothing to warm: no CUDA in this process

    def run(self):
        backoff, t_start = Backoff(), time.perf_counter()
        while True:
            got, up, rc = self._attempt()
            what, why = decide(self.live, self._stop.is_set(), rc, got, up, self.reconnects,
                               None, self.a.reconnect_files)
            if what == "end":
                break
            delay = backoff.next_delay(restart=healthy(got, up))
            self.reconnects += 1
            note_loss(self.gaps, self.frames, why, delay, round(time.time(), 3))
            if self._stop.wait(delay):
                why = "stopped"
                break
        self.ended, self.wall = why, time.perf_counter() - t_start

    def _attempt(self):                     # -> (frames, seconds delivering, exit code)
        clock = SourceClock(self.fps)
        cmd = plain_cmd(self.make(self.frames), self.enc, len(self.segments))
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, bufsize=0)  # 'q' unbuffered
        watch = PlainWatcher(self.proc.stdout, self.out, self.fps, self.settings,
                             clock, [], None, None, seg_s=self.a.seg_s)
        prog = Progress(self.proc.stderr, clock, self._resumed)
        watch.start(), prog.start()
        spawned = time.perf_counter()
        while self.proc.poll() is None:     # watchdog: silent for stall_s, or no exit
            now = time.perf_counter()       # 15 s after 'q' -> kill (our own child only)
            if (now - (clock.t_new or spawned) > self.a.stall_s or
                    (self._stop.is_set() and now - self._stop_at > 15)):
                self.proc.kill()
            time.sleep(0.5)
        prog.join(5), watch.join(10)
        self.segments += watch.segments
        self.latency += watch.latency_s
        self.frames += clock.frames
        self.ff = {k: v + clock.ff[k] for k, v in self.ff.items()}
        self.errors = (self.errors + self.redact(prog.errors))[-2000:]
        if clock.t0 is not None:
            self.t_first = self.t_first or clock.t0
            self.t_last = clock.t_last
            self.lags.append(clock.lag_s())
        up = (clock.t_last - clock.t0) if clock.t0 is not None else 0.0
        return clock.frames, up, (None if self.proc.returncode is None else
                                  self.proc.returncode)

    def _resumed(self):                     # first frame of an attempt closes the gap
        if self.gaps and self.gaps[-1]["resumed_unix"] is None:
            self.gaps[-1]["resumed_unix"] = round(time.time(), 3)

    def stop(self):
        self._stop_at = time.perf_counter()
        self._stop.set()
        try:
            if self.proc and self.proc.poll() is None:    # a dead one has no stdin
                self.proc.stdin.write(b"q")
        except OSError:
            pass
