"""NVENC session count on the whole card, sampled during a multi-stream run.

Why: rules/video_w2.yaml asks for the NVENC session count beside max K. Consumer
GeForce drivers have capped concurrent NVENC sessions (historically 3, later 5, then 8),
so K streams = K sessions of ours can hit that cap before any speed limit; and the card
count also shows encoders of OTHER programs sharing the engine during the run.
nvidia-smi reports the card total only (no per-process split on Windows/WDDM); our own
count is simply K (one hevc_nvenc encoder per stream).
"""
import subprocess
import threading


def nvenc_sessions():
    """Encoder sessions open on the whole card (nvidia-smi), or None."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=encoder.stats.sessionCount",
                              "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=5).stdout
        return int(out.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class NvencSampler(threading.Thread):
    """Peak NVENC session count on the card (ours + any other program's)."""

    def __init__(self, period=2.0):
        super().__init__(daemon=True)
        self.period, self.peak, self._halt = period, None, threading.Event()

    def run(self):
        while not self._halt.wait(self.period):
            n = nvenc_sessions()
            self.peak = n if self.peak is None else max(self.peak, n or 0)

    def stop(self):
        self._halt.set()
