"""Input breakers for edge/killtest.py: they break a running multi-stream input for real.

Server: the stand-in 'camera'. A one-client ffmpeg TCP server (MPEG-TS, -c copy, -re)
restarted by a supervisor whenever it exits, as a camera comes back after a reboot;
take_down() kills it and keeps it down for a while. decoders(): our own decoder
children (ffmpeg writing raw frames to pipe:1; encoders read pipe:0 and also print
their segment list on pipe:1, so the LAST argument decides). act(): the one break.
Only processes this Python started are ever touched (psutil children of ourselves).
"""
import subprocess
import threading
import time

import psutil

from edge.ingest import FFMPEG


class Server(threading.Thread):
    """Keeps a one-client TCP server of the clip up; take_down() kills it for a while."""

    def __init__(self, clip, port):
        super().__init__(daemon=True)
        self.cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-re",
                    "-stream_loop", "-1", "-i", clip, "-an", "-c:v", "copy", "-f", "mpegts",
                    f"tcp://127.0.0.1:{port}?listen=1"]
        self.proc, self.down_until, self.starts, self.halt = None, 0.0, 0, threading.Event()

    def run(self):
        while not self.halt.wait(0.05):
            if time.perf_counter() < self.down_until:
                continue
            self.proc, self.starts = subprocess.Popen(
                self.cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), self.starts + 1
            while self.proc.poll() is None and not self.halt.wait(0.05):
                pass
        self.take_down(0)

    def take_down(self, seconds):
        self.down_until = time.perf_counter() + seconds
        if self.proc and self.proc.poll() is None:
            self.proc.kill()


def decoders():
    """Our decoder children: ffmpeg writing raw frames to pipe:1 (the encoders read pipe:0)."""
    out = []
    for p in psutil.Process().children(recursive=True):
        try:
            cmd = p.cmdline()
            out += [p] if cmd and cmd[-1] == "pipe:1" and "pipe:0" not in cmd else []
        except psutil.Error:
            pass
    return out


def act(a, server, log):
    """Wait for the first decoder, then kill_at s later break the input once."""
    while not decoders():
        time.sleep(0.1)
    time.sleep(a.kill_at)
    log.append({"action": a.mode, "unix": round(time.time(), 3), "down_s": a.down_s})
    if a.mode == "server":
        server.take_down(a.down_s)
    for p in decoders() if a.mode != "server" else []:
        p.kill() if a.mode == "decoder" else p.suspend()
        if a.mode == "stall":
            time.sleep(a.down_s)
            if p.is_running():
                p.resume()                     # the watchdog should have killed it
