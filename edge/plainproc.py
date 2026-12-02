"""Plain profile without Python in the frame path: ONE ffmpeg per stream (decode ->
hevc_nvenc -> 2-s segments), its progress read on stderr, its clock reconstructed.

Why (measured 2026-12-02, results/w2/realtime_e1.txt): in the relay every raw frame
crosses Python twice; for plain hevc_nvenc that is pure copying, and one process moving
~1.2 GB/s became the limit (8 x 1080p and 6 x 2592x1520 fell behind, encoder writes p95
~125 ms) while bare ffmpeg per stream kept real time at 12 x 1080p and 8 x 2592x1520.
Same decoder input (streamio.resume_cmd) and encoder (encode.encoder_cmd).

What replaces the per-frame timestamps of the relay (SourceClock): ffmpeg prints
`frame=N` every 0.1 s (-progress pipe:2 -stats_period 0.1). Under -re (or a live
camera) frame N cannot exist before start + N / fps, so t0 = min over samples of (wall -
N / fps) estimates the source clock's start; frame i is "due" at t0 + i / fps. segments.SegmentWatcher then measures
close->written as written - due(last frame of the segment): encoder delay, segment
split and sidecar, PLUS any lag behind the source clock (a stricter reading than the
relay's). A slow pipeline shows up as input lag = (last wall - t0) - N / fps, the E1
validity guard. It is NOT drop-free by construction: the segment muxer makes ffmpeg's
output constant-rate, so frames whose timestamps crowd are dropped and gaps are filled
by duplicates; ffmpeg's own drop_frames / dup_frames are kept (review 2026-12-02).
"""
import threading
import time

from edge.camera import mask
from edge.segments import SegmentWatcher


def plain_cmd(dec_cmd, enc_cmd, start_number=0):
    """One ffmpeg: decoder input side (up to -an, without -nostdin so 'q' on stdin ends
    it cleanly and flushes the last segment) + encoder output side (after pipe:0)."""
    head = [x for x in dec_cmd[:dec_cmd.index("-an") + 1] if x != "-nostdin"]
    tail = enc_cmd[enc_cmd.index("pipe:0") + 1:]
    j = tail.index("-segment_list")                    # numbering continues after a restart
    tail = tail[:j] + ["-segment_start_number", str(start_number)] + tail[j:]
    return head + ["-progress", "pipe:2", "-stats_period", "0.1"] + tail


class SourceClock:
    """Stands in for the relay's pushed_at list: clock[i] = due time of frame i."""

    def __init__(self, fps):
        self.fps, self.t0, self.frames, self.t_last, self.t_new = fps, None, 0, None, None
        self.ff = {"drop_frames": 0, "dup_frames": 0}   # ffmpeg's counters, this attempt

    def seen(self, n, wall):
        """t_last: last progress line (lag); t_new: last time the count GREW (stall
        watchdog: ffmpeg keeps printing the same frame= while its input is stuck)."""
        self.t0 = wall - n / self.fps if self.t0 is None else min(self.t0, wall - n / self.fps)
        self.t_new = wall if n > self.frames else self.t_new
        self.frames, self.t_last = n, wall

    def __len__(self):            # SegmentWatcher's "frame known" check: once started,
        return 0 if self.t0 is None else 1 << 40     # every frame of it has a due time

    def __getitem__(self, i):
        return self.t0 + i / self.fps

    def lag_s(self):
        """Seconds behind the source clock at the last progress sample."""
        return None if self.t0 is None else (self.t_last - self.t0) - self.frames / self.fps


class Progress(threading.Thread):
    """Reads ffmpeg's stderr: `frame=N` lines feed the clock, other non key=value lines
    (errors) are kept masked (a camera URL may appear in them)."""

    def __init__(self, stream, clock, on_first=None):
        super().__init__(daemon=True)
        self.stream, self.clock, self.on_first, self.errors = stream, clock, on_first, ""

    def run(self):
        for raw in iter(self.stream.readline, b""):
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("frame="):
                n = int(line[6:] or 0)
                if n > 0:
                    if self.clock.t0 is None and self.on_first:
                        self.on_first()
                    self.clock.seen(n, time.perf_counter())
            elif line.split("=", 1)[0] in self.clock.ff:       # cumulative in ffmpeg
                self.clock.ff[line.split("=", 1)[0]] = int(line.split("=", 1)[1] or 0)
            elif "=" not in line or " " in line.split("=", 1)[0]:
                self.errors = (self.errors + mask(line) + "\n")[-2000:]


class PlainWatcher(SegmentWatcher):
    """Media times from the first frame: a live RTSP input's first pts is not 0 (cam402,
    2026-12-02: ~1.08 s; first segment listed 0-3.08 s, splits at 1.08 + 2k s), so
    close->written read -0.9 s. Offset = first end - seg_s (0 for files), removed from
    every segment. Not setpts on the picture: behind a filter ffmpeg re-timed 30 fps
    sources to 25, and with passthrough NVENC coded different bytes (407 vs ~3100 kbit/s)."""

    def __init__(self, *args, seg_s=2.0, **kw):
        super().__init__(*args, **kw)
        self.seg_s, self.offset = seg_s, None

    def _close(self, name, start, end):
        if self.offset is None:
            self.offset = max(0.0, round(end - self.seg_s, 3))
        super()._close(name, max(0.0, start - self.offset), end - self.offset)
