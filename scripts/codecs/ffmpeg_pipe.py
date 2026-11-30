"""Run ffmpeg on a list of frames streamed into its stdin.

Why not subprocess.run(input=...): a 10-s GOP is 300 frames (~530 MB as BGR), and
np.stack(frames).tobytes() would hold two more copies of it in every worker. Here a
thread writes one frame at a time while the main thread reads the output.
stderr goes to a temp file so a chatty ffmpeg can never fill a pipe and deadlock
against the stdout read; its text is raised if ffmpeg fails.
"""
import subprocess
import tempfile
import threading

import numpy as np

from x265 import FFMPEG


def stream_frames(args, frames):
    """stdout of `ffmpeg -loglevel error <args>` with the frames (uint8 arrays) on stdin."""
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen([FFMPEG, "-loglevel", "error", *args], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=err)

        def feed():
            try:
                for f in frames:
                    p.stdin.write(np.ascontiguousarray(f).data)
            except OSError:              # ffmpeg died; its message is in stderr
                pass
            finally:
                p.stdin.close()
        t = threading.Thread(target=feed, daemon=True)
        t.start()
        out = p.stdout.read()
        t.join()
        if p.wait():
            err.seek(0)
            raise RuntimeError(err.read().decode(errors="replace"))
    return out
