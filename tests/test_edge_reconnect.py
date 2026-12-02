"""edge/reconnect.py: backoff, retry decisions, one gap per outage, gaps per segment.

Pure logic, plain numbers: no process, no clock, no video.
"""
from edge.reconnect import Backoff, decide, gaps_in, note_loss


def test_backoff_doubles_caps_and_restarts():
    b = Backoff(1, 2, 30)
    assert [b.next_delay() for _ in range(7)] == [1, 2, 4, 8, 16, 30, 30]
    assert b.next_delay(restart=True) == 1 and b.next_delay() == 2


def test_decide_cases():
    assert decide(False, False, 0, 10, 5, 0) == ("end", "end of input")
    assert decide(True, True, 1, 10, 5, 0) == ("end", "stopped")
    assert decide(False, False, 1, 10, 5, 0)[0] == "end"            # file died, no flag
    assert decide(False, False, 1, 10, 5, 0, reconnect_files=True)[0] == "retry"
    assert decide(True, False, 0, 10, 5, 0) == ("retry", "stream lost (code 0)")
    assert decide(True, False, None, 3, 5, 0) == ("retry", "stall")
    assert decide(True, False, 1, 0, 0, 4, max_retries=4)[0] == "end"


def test_gaps_land_in_exactly_one_segment():
    gaps, seqs = [{"after_seq": 5}], [0, 1, 2, 3, 4, 6, 7, 8]      # seq 5 was dropped
    assert gaps_in(gaps, seqs, 0, 3) == [] and gaps_in(gaps, seqs, 4, 7) == gaps
    assert gaps_in(gaps, seqs, 0, 4) == [] and gaps_in(gaps, seqs, 5, 99) == gaps


def test_one_outage_is_one_gap_however_many_attempts():
    gaps = []
    note_loss(gaps, 10, "stream lost (code 0)", 1.0, 100.0)
    note_loss(gaps, 10, "no frames", 2.0, 104.0)            # still down: same gap
    assert len(gaps) == 1 and gaps[0]["attempts"] == 2 and gaps[0]["waited_s"] == 3.0
    assert gaps[0]["reason"] == "stream lost (code 0)"
    gaps[0]["resumed_unix"] = 110.0                         # a frame came back
    note_loss(gaps, 50, "stall", 1.0, 200.0)
    assert len(gaps) == 2 and gaps[1]["after_seq"] == 50
