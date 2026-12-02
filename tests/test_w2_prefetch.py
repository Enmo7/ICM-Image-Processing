"""scripts/w2/decoded.prefetched: results in job order, never more than `depth` ahead."""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "w2"))
import decoded                                                  # noqa: E402


def test_order_kept_and_lookahead_bounded(monkeypatch):
    started, lock = [], threading.Lock()

    def fake(k, delay):                     # stands in for one stream's decode
        with lock:
            started.append(k)
        time.sleep(delay)
        return k

    monkeypatch.setattr(decoded, "sampled_arrays", fake)
    jobs = [(k, 0.05 * (5 - k)) for k in range(5)]    # later jobs finish faster
    got = []
    for k in decoded.prefetched(jobs, depth=2):
        with lock:
            assert len(started) <= k + 1 + 2   # the current one + at most 2 ahead
        got.append(k)
    assert got == [0, 1, 2, 3, 4]


def test_empty_and_short_job_lists(monkeypatch):
    monkeypatch.setattr(decoded, "sampled_arrays", lambda k: k * 10)
    assert list(decoded.prefetched([], depth=2)) == []
    assert list(decoded.prefetched([(1,)], depth=3)) == [10]
