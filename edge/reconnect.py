"""Reconnect policy for a live input: when to retry, after how long, when to give up.

Pure logic (no processes, no clock reads), so tests/test_edge_multi.py drives it with
fake numbers. resilient.py applies it to the real decoder process.

Why exponential backoff: a camera that rebooted answers again after ~30-90 s; retrying
every 0.1 s in that time floods the NVR with RTSP handshakes (some lock the account),
while a fixed long wait makes every short network blip cost that long. So the delay
starts small (1 s) and doubles up to a ceiling (30 s). Full jitter is NOT used: one
process, a handful of cameras, no thundering herd to spread.

Why the delay resets only after the stream was healthy for `healthy_s`: a camera that
accepts the connection and drops it after one frame would otherwise be retried at the
base delay forever, i.e. a tight loop.
"""


class Backoff:
    """1, 2, 4, ... seconds, capped at `cap`; reset() after a healthy stretch."""

    def __init__(self, base=1.0, factor=2.0, cap=30.0):
        if base <= 0 or factor < 1 or cap < base:
            raise ValueError("need base > 0, factor >= 1, cap >= base")
        self.base, self.factor, self.cap = base, factor, cap
        self.attempt = 0                  # failures since the last healthy stretch

    def next_delay(self, restart=False):
        """Seconds to wait before the next attempt; grows with each call. restart=True
        (the stream was healthy before this loss) starts the series over first."""
        if restart:
            self.reset()
        d = min(self.cap, self.base * self.factor ** self.attempt)
        self.attempt += 1
        return d

    def reset(self):
        self.attempt = 0


def decide(live, stopping, returncode, frames, uptime_s, retries, max_retries=None,
           reconnect_files=False):
    """What to do after the decoder process ended: ("end", reason) or ("retry", why).

    live            network source (camera): ANY end is a loss, ffmpeg may exit 0 too
    stopping        the run asked the input to stop (time limit, Ctrl-C): never retry
    returncode      decoder exit code (0 = clean end of file); None = still running
    frames          frames delivered by this attempt (0 = it never came up)
    uptime_s        seconds this attempt delivered frames (first to last)
    retries         reconnects so far in this run
    max_retries     None = forever (a live camera must not end the run on its own)
    reconnect_files a file that DIED (exit != 0, e.g. the process was killed) is
                    restarted where it stopped; a clean end of file is the end
    """
    if stopping:
        return "end", "stopped"
    if not live and returncode == 0:
        return "end", "end of input"
    if not live and not reconnect_files:
        return "end", f"decoder exited with code {returncode}"
    if max_retries is not None and retries >= max_retries:
        return "end", f"gave up after {retries} reconnects"
    why = "stall" if returncode is None else (
        "no frames" if frames == 0 else f"stream lost (code {returncode})")
    return "retry", why


def healthy(frames, uptime_s, healthy_s=10.0):
    """True when the attempt ran long enough that the backoff should start over."""
    return frames > 0 and uptime_s >= healthy_s


def note_loss(gaps, seq, why, delay_s, now_unix):
    """Record one failed attempt. An outage is ONE gap however many reconnect attempts it
    takes: while the newest gap has not resumed (no frame since), the attempt is added to
    it (attempts, waited_s); otherwise a new gap opens before source frame `seq`."""
    if gaps and gaps[-1]["resumed_unix"] is None:
        g = gaps[-1]
        g["attempts"], g["waited_s"] = g["attempts"] + 1, g["waited_s"] + delay_s
        return g
    gaps.append(g := {"after_seq": seq, "reason": why, "attempts": 1, "waited_s": delay_s,
                      "lost_unix": now_unix, "resumed_unix": None})
    return g


def gaps_in(gaps, seqs, first, last):
    """Gaps to mark in the sidecar of output frames first..last.

    A gap sits just before source frame `after_seq`; seqs[i] is the source seq of output
    frame i. The segment owning it is the one with seqs[first-1] < after_seq <=
    seqs[last], so every gap lands in exactly one segment even when the first frame
    after it was dropped by the queue."""
    last = min(last, len(seqs) - 1)          # the end may round past the last frame
    if first > last:
        return []
    lo = seqs[first - 1] if first > 0 else -1
    return [dict(g) for g in list(gaps) if lo < g["after_seq"] <= seqs[last]]
