"""Ingest that survives a lost stream: restart the decoder with backoff, mark the gap.

Same contract as ingest.Ingest (DropQueue of (seq, t_arrival, frame), seq counted over
all attempts) plus `reconnects` (attempts), `ended` (reconnect.decide) and `gaps`: one
per outage (reconnect.note_loss), resumed_unix set by its first frame back. A watchdog
kills a decoder silent for `stall_s` (a frozen RTSP session may never close): a loss,
not the end. make_cmd(frames_so_far) builds each attempt (a restarted FILE resumes
where it stopped); `spawn` is injectable for fake processes. Stored text is mask()ed.
"""
import subprocess
import threading
import time

import numpy as np

from edge.camera import mask
from edge.reconnect import Backoff, decide, healthy, note_loss
from edge.streamio import popen_big, read_exact


class ResilientIngest(threading.Thread):
    def __init__(self, make_cmd, shape, queue, live, spawn=popen_big, stall_s=30.0,
                 backoff=None, max_retries=None, reconnect_files=False):
        super().__init__(daemon=True)            # shape: streamio.frame_shape
        self.make_cmd, self.size, self.queue = make_cmd, tuple(shape), queue
        self.live, self.reconnect_files, self.max_retries = live, reconnect_files, max_retries
        self.spawn, self.stall_s, self.backoff = spawn, stall_s, backoff or Backoff()
        self.frames, self.t_first, self.t_last, self.stderr = 0, None, None, ""
        self.reconnects, self.gaps, self.ended, self.proc = 0, [], None, None
        self.drops = []                          # (seq, perf time) of each full-queue put
        self._stopping, self._stalled, self._t_attempt = threading.Event(), False, 0.0

    def run(self):
        threading.Thread(target=self._watchdog, daemon=True).start()
        while True:
            got, up, rc = self._attempt()
            what, why = decide(self.live, self._stopping.is_set(),
                               None if self._stalled else rc, got, up, self.reconnects,
                               self.max_retries, self.reconnect_files)
            if what == "end":
                break
            delay = self.backoff.next_delay(restart=healthy(got, up))
            self.reconnects += 1
            note_loss(self.gaps, self.frames, why, delay, round(time.time(), 3))
            if self._stopping.wait(delay):
                why = "stopped"
                break
        self.ended = why
        self.queue.close()

    def _attempt(self):                       # -> (frames, seconds delivering, exit code)
        n = int(np.prod(self.size))
        self._stalled, self._t_attempt, got, t0 = False, time.perf_counter(), 0, None
        try:
            self.proc = self.spawn(self.make_cmd(self.frames), n)
        except OSError as e:
            self.stderr = (self.stderr + mask(f"spawn failed: {e}\n"))[-4000:]
            return 0, 0.0, -1
        threading.Thread(target=self._drain_err, args=(self.proc,), daemon=True).start()
        while not self._stopping.is_set():
            if (buf := read_exact(self.proc.stdout, n)) is None:   # EOF, lost, killed
                break
            now = self._t_attempt = time.perf_counter()
            t0, self.t_first, self.t_last = t0 or now, self.t_first or now, now
            if got == 0 and self.gaps and self.gaps[-1]["resumed_unix"] is None:
                self.gaps[-1]["resumed_unix"] = round(time.time(), 3)
            if self.queue.put((self.frames, now,        # full queue: oldest dropped
                               np.frombuffer(buf, np.uint8).reshape(self.size))):
                self.drops.append((self.frames, now))
            self.frames, got = self.frames + 1, got + 1
        return got, (self.t_last - t0) if t0 else 0.0, self._reap()

    def _reap(self):                          # NOT killed first: clean EOF stays code 0
        try:
            return self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:        # pipe closed but the process hangs
            self._kill()
            return self.proc.wait()

    def _watchdog(self):                      # kill a decoder silent for stall_s
        while not self._stopping.wait(1.0) and self.ended is None:
            if self.proc and time.perf_counter() - self._t_attempt > self.stall_s:
                self._stalled = True
                self._kill()

    def _kill(self):                          # only ever our own decoder child
        if self.proc and self.proc.poll() is None:
            self.proc.kill()

    def _drain_err(self, proc):               # a full stderr pipe would stall ffmpeg
        text = proc.stderr.read().decode("utf-8", "replace")
        self.stderr = (self.stderr + mask(text))[-4000:]

    def stop(self):
        self._stopping.set()
        self._kill()
