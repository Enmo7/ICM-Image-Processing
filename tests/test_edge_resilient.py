"""edge/resilient.py with fake decoders: resume after a kill, one gap per outage, a
stalled decoder killed by the watchdog, credentials masked in every stored message.

No ffmpeg and no video: the decoder is a fake process whose stdout yields tiny frames.
"""
import io
import threading

from edge.dropqueue import DropQueue
from edge.reconnect import Backoff
from edge.resilient import ResilientIngest

URL = "rtsp://admin:S3cret@10.0.0.9:554/ch1"
FRAME = bytes(2 * 2 * 3)                     # one 2x2 BGR frame


class FakeProc:
    """Decoder stand-in: `n` frames then exit `rc`; hang=True blocks until killed."""

    def __init__(self, n, rc, hang=False):
        self.stdout, self.stderr = io.BytesIO(FRAME * n), io.BytesIO(b"fake: " + URL.encode())
        self.rc, self.hang, self.killed, self.returncode = rc, hang, threading.Event(), None
        if hang:
            self.stdout.readinto = lambda mv: self.killed.wait(10) and 0

    def poll(self):
        return self.returncode

    def kill(self):
        self.killed.set()
        self.returncode = -9

    def wait(self, timeout=None):
        self.returncode = self.returncode if self.returncode is not None else self.rc
        return self.returncode


def ingest(procs, live, **kw):
    calls, q = [], DropQueue(100)

    def spawn(cmd, n):
        calls.append(cmd)
        p = procs.pop(0)
        if isinstance(p, Exception):
            raise p
        return p
    ing = ResilientIngest(lambda frames: frames, (2, 2, 3), q, live, spawn=spawn,
                          backoff=Backoff(0.01, 2, 0.05), **kw)
    ing.start()
    ing.join(10)
    assert not ing.is_alive()
    return ing, calls, q


def test_live_outage_with_failed_retries_is_one_resumed_gap():
    ing, _, _ = ingest([FakeProc(3, 0), FakeProc(0, 1), FakeProc(2, 0)], live=True,
                       max_retries=2)
    assert ing.reconnects == 2 and len(ing.gaps) == 1
    g = ing.gaps[0]
    assert g["after_seq"] == 3 and g["attempts"] == 2 and g["resumed_unix"] is not None


def test_killed_file_decoder_resumes_and_marks_the_gap():
    ing, calls, q = ingest([FakeProc(3, 1), FakeProc(2, 0)], live=False,
                           reconnect_files=True)
    assert (ing.frames, ing.reconnects, ing.ended) == (5, 1, "end of input")
    assert calls == [0, 3]                    # second attempt resumes after frame 3
    g = ing.gaps[0]
    assert g["after_seq"] == 3 and g["resumed_unix"] >= g["lost_unix"]
    assert [q.get(0)[0] for _ in range(5)] == [0, 1, 2, 3, 4] and q.closed


def test_live_spawn_errors_are_masked_and_bounded():
    errs = [OSError(f"cannot open {URL}") for _ in range(4)]
    ing, _, _ = ingest(errs, live=True, max_retries=3)
    assert ing.ended == "gave up after 3 reconnects" and ing.reconnects == 3
    assert "S3cret" not in ing.stderr and "admin" not in ing.stderr
    assert "rtsp://***@10.0.0.9" in ing.stderr


def test_stalled_live_decoder_is_killed_and_retried():
    ing, _, _ = ingest([FakeProc(0, 0, hang=True), FakeProc(1, 0)], live=True,
                       stall_s=0.2, max_retries=1)
    assert ing.gaps[0]["reason"] == "stall" and ing.frames == 1
    assert ing.ended == "gave up after 1 reconnects"
    assert "S3cret" not in ing.stderr
