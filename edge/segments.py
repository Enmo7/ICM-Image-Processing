"""Segment bookkeeping: when each segment closed, when it was written, its sidecar.

ffmpeg's segment muxer prints "seg_00003.ts,6.000000,8.000000" on its segment list
(stdout, see encode.py) right AFTER it closes that file. A thread reads those lines.

Latency definition (rules/video_v2.yaml: p95 close->written <= 2.0 s):
  close   = wall time at which the LAST frame of the segment was handed to the encoder
            (the media for that segment is complete from the camera's point of view);
  written = wall time at which the segment file is closed AND its JSON sidecar
            (boxes of every detection inside the segment, settings) is on disk.
The difference is everything the edge box adds after the fact: encoder delay, the wait
for the first frame of the next segment (that is what triggers the split), the mux,
and the sidecar write.

start_s/end_s are MEDIA time (frames / nominal fps); on a live camera they drift from
the clock (rate error, dropped frames). So each sidecar also carries `unix_s`: the wall
clock (epoch seconds) at which its first and last frame were handed to the encoder,
which is what a later "what happened at 14:05" lookup needs.
"""
import json
import threading
import time
from pathlib import Path

from edge.reconnect import gaps_in


class SegmentWatcher(threading.Thread):
    def __init__(self, stdout, out_dir, fps, settings, pushed_at, detections,
                 gaps=None, seqs=None):
        """gaps/seqs (multi-stream, resilient.py): input losses and the source seq of
        each output frame; when given, each sidecar lists the gaps inside it."""
        super().__init__(daemon=True)
        self.gaps, self.seqs = gaps, seqs
        self.stdout, self.out_dir, self.fps = stdout, Path(out_dir), fps
        self.settings = settings
        self.pushed_at = pushed_at      # list: wall time per output frame (run.py)
        self.detections = detections    # list: (output index, boxes) (detect.py)
        self.segments = []              # one dict per closed segment
        self.latency_s = []
        self.epoch = time.time() - time.perf_counter()     # perf_counter -> unix time

    def run(self):
        for raw in iter(self.stdout.readline, b""):
            parts = raw.decode("utf-8", "replace").strip().split(",")
            if len(parts) < 3:
                continue
            self._close(parts[0], float(parts[1]), float(parts[2]))

    def _close(self, name, start, end):
        """Write the sidecar of one closed segment and record its latency."""
        path = self.out_dir / name
        first, last = round(start * self.fps), round(end * self.fps) - 1
        boxes = [{"frame": i, "boxes": [[round(v, 1) for v in b] for b in bs]}
                 for i, bs in list(self.detections) if first <= i <= last]
        known = [round(self.epoch + self.pushed_at[i], 3) for i in (first, last)
                 if 0 <= i < len(self.pushed_at)]
        side = {"segment": name, "start_s": start, "end_s": end, "frames": [first, last],
                "unix_s": known, "bytes": path.stat().st_size, "detections": boxes,
                "settings": self.settings}
        if self.gaps is not None:
            side["gaps"] = gaps_in(self.gaps, self.seqs, first, last)
        path.with_suffix(".json").write_text(json.dumps(side))
        written = time.perf_counter()
        # the last frame may be unknown at shutdown (encoder flush): no latency then
        if 0 <= last < len(self.pushed_at):
            self.latency_s.append(written - self.pushed_at[last])
        self.segments.append({"name": name, "bytes": side["bytes"],
                              "start_s": start, "end_s": end})
