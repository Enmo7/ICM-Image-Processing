"""Run metrics: percentiles, resource sampling, and the end-of-run summary.

GPU memory is sampled in a thread two ways (see gpumem.py): the whole card with
nvidia-smi (idle reading before the models load, then the peak), and this pipeline's
own processes (python + ffmpeg children) from the Windows GPU counter. Only the second
answers rules/video_v2.yaml's "added VRAM <= 1 GB" on a shared card; the first is kept
to show how much the OTHER program moved. torch's own peak is reported beside them.
"""
import threading
import time

import numpy as np
import psutil

from edge.gpumem import gpu_used_mib, own_gpu_mib


def pct(values, q):
    """q-th percentile of a list, or None if it is empty (never a made-up 0)."""
    return round(float(np.percentile(values, q)), 4) if len(values) else None


class GpuSampler(threading.Thread):
    """Every `period` s: GPU memory (card and own) and this pipeline's CPU time.

    CPU = user+system seconds of this process and its ffmpeg children (last reading
    per pid, since a child's times vanish when it exits). Machine-wide psutil.cpu_percent
    was tried and is wrong on this 80-core Windows box (100 % while the OS counter
    showed ~10 %), so the pipeline's own share is reported: cpu_s / (wall * cores)."""

    def __init__(self, period=2.0):
        super().__init__(daemon=True)
        self.period, self.baseline, self.peak = period, gpu_used_mib(), None
        self.own_peak, self.samples = None, []       # samples: [s since start, card, own]
        self.cpu_by_pid, self.cores = {}, psutil.cpu_count()
        self._stop = threading.Event()

    def run(self):
        me, t0 = psutil.Process(), time.perf_counter()
        while not self._stop.is_set():
            procs = [me] + me.children(recursive=True)
            for p in procs:
                try:
                    t = p.cpu_times()
                    self.cpu_by_pid[p.pid] = t.user + t.system
                except psutil.Error:             # child exited between list and read
                    pass
            card, own = gpu_used_mib(), own_gpu_mib([p.pid for p in procs])
            self.peak = card if self.peak is None else max(self.peak, card or 0)
            self.own_peak = own if self.own_peak is None else max(self.own_peak, own or 0)
            self.samples.append([round(time.perf_counter() - t0, 1), card,
                                 own and round(own, 1)])  # other programs = card - own
            self._stop.wait(self.period)

    def stop(self):
        self._stop.set()


def summary(stats):
    """Text block from the run's stats dict (see run.py for the keys).

    Input fps is timed on the decoder side (first to last frame read), output fps on
    the encoder side (first to last frame written): the old version divided both by the
    input span, so "output fps" could not show an encoder falling behind."""
    seg, wall = stats["segments"], stats["wall_s"]
    lat, det = stats["close_to_written_s"], stats["detect_ms"]
    total = sum(s["bytes"] for s in seg)
    media_s = stats["frames_out"] / stats["fps"] if stats["fps"] else 0
    fin = (stats["frames_in"] - 1) / max(stats["ingest_s"], 1e-9)
    fout = (stats["frames_out"] - 1) / max(stats["push_s"], 1e-9)
    lines = [
        f"ended                {stats['ended']}",
        f"wall time            {wall:.1f} s, media written {media_s:.1f} s",
        f"frames in / out      {stats['frames_in']} / {stats['frames_out']}",
        f"input fps / output   {fin:.2f} / {fout:.2f} (source {stats['fps']:.3f})",
        f"dropped frames       {stats['dropped']}, sent unsmoothed {stats['unsmoothed']}",
        f"segments             {len(seg)}, {total} bytes, "
        f"{total * 8 / max(media_s, 1e-9) / 1000:.1f} kbit/s of media",
        f"detect latency ms    p50 {pct(det, 50)}  p95 {pct(det, 95)}  (n={len(det)})",
        f"close->written s     p50 {pct(lat, 50)}  p95 {pct(lat, 95)}  (n={len(lat)})",
        f"GPU MiB, own procs   peak {stats['gpu_own_peak']}  (torch peak "
        f"{stats['torch_peak_mib']:.0f})",
        f"GPU MiB, whole card  idle {stats['gpu_idle']}  peak {stats['gpu_peak']}",
        f"pipeline CPU         {stats['cpu_s']:.1f} s = "
        f"{100 * stats['cpu_s'] / (wall * stats['cores']):.2f} % of {stats['cores']} cores",
        f"detections           skipped {stats['detect_skipped']} (busy), "
        f"failed {len(stats['detect_errors'])}",
    ]
    return "\n".join(lines)
