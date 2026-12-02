"""Pipes of the offline (deterministic) encoder: decoder, elementary-stream encoders.

Why not edge/ingest.py's decoder: it replays at real speed (-re) and its reader drops
frames when the loop is slow. Offline, every frame must be decoded, processed and coded
exactly once, as fast as the machine allows, so two runs see identical input.
- `-fps_mode passthrough`: one raw frame per decoded frame. A constant-rate output
  could duplicate or drop frames of a variable-rate file (pub_hermanus: 22.23 fps
  measured, 22.25 tbr), and frame N of every arm must be frame N of the source.
- readinto() a preallocated buffer with the default pipe buffering: on this machine a
  huge `bufsize` (as in ingest.py) read 2592x1520 frames at 19 fps, the default at 55.
- Elementary .hevc output: the rules compare HEVC payload bytes, and an Annex-B stream
  has no container timing to get wrong (week-1 review: Matroska joins duplicated frames).
- One writer thread per encoder: pipe writes release the GIL, so 5 encoders are fed
  in parallel instead of one after the other.
"""
import queue
import subprocess
import threading

import numpy as np

from edge.ingest import FFMPEG


def decoder_cmd(source, seconds=None, hwaccel=True):
    """ffmpeg: every decoded frame of `source` (first `seconds`) as raw BGR on stdout."""
    return [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin",
            *(["-hwaccel", "cuda"] if hwaccel else []), "-i", str(source),
            *(["-t", f"{seconds}"] if seconds else []), "-an", "-fps_mode", "passthrough",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]


def read_frames(cmd, width, height):
    """Yield every frame of the decoder as an HxWx3 uint8 array (a fresh copy each)."""
    n = width * height * 3
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    try:
        while True:
            buf = bytearray(n)
            view, got = memoryview(buf), 0
            while got < n and (r := p.stdout.readinto(view[got:])):
                got += r
            if got < n:                       # end of stream (a partial frame is none)
                break
            yield np.frombuffer(buf, np.uint8).reshape(height, width, 3)
    except GeneratorExit:                     # the caller stopped early: not an error
        p.kill()
        raise
    finally:
        p.stdout.close()
        code = p.wait()
    if code != 0:                             # reached only after a full read
        raise RuntimeError(f"decoder exited with {code}")


def es_encoder_cmd(width, height, fps, codec_args, path):
    """ffmpeg reading raw BGR on stdin, writing an elementary HEVC stream to `path`."""
    return [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
            "-r", f"{fps}", "-i", "pipe:0", *codec_args, "-f", "hevc", str(path)]


class Writer(threading.Thread):
    """Feeds one encoder process from a small queue; close() ends the stream."""

    def __init__(self, cmd, log_path):
        super().__init__(daemon=True)
        self.log = open(log_path, "wb")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self.log)
        self.q, self.frames = queue.Queue(maxsize=4), 0
        self.start()

    def put(self, data):
        self.q.put(data)

    def run(self):
        # a dead encoder must not block the main loop on a full queue: keep draining
        self.error = None
        while (data := self.q.get()) is not None:
            if self.error is None:
                try:
                    self.proc.stdin.write(data)
                    self.frames += 1
                except OSError as e:
                    self.error = e

    def close(self):
        """Flush, close stdin, wait for the encoder; raises if it failed."""
        self.q.put(None)
        self.join()
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        code = self.proc.wait()
        self.log.close()
        if code != 0 or self.error is not None:
            raise RuntimeError(f"encoder exited with {code}, see {self.log.name}")
