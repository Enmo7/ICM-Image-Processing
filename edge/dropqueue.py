"""A bounded frame queue that never blocks the producer: when full it drops and counts.

Why not queue.Queue(maxsize): its put() blocks when full. Here the producer is the
thread reading the decoder's pipe; if it blocks, ffmpeg's pipe fills, ffmpeg stops
reading the socket, and the camera (or its RTSP server) eventually drops US, often with
a reconnect storm. A live pipeline must instead stay current and admit it fell behind.

Policy: drop the OLDEST frame. The newest frame is the one closest to "now"; keeping
old ones would only grow latency. Every drop is counted so the run report shows it
(the real-time rule in rules/video_v2.yaml demands 0 dropped frames).
"""
import collections
import threading


class DropQueue:
    def __init__(self, maxsize):
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.maxsize = maxsize
        self._q = collections.deque()
        self._cv = threading.Condition()
        self.dropped = 0        # frames thrown away because the consumer was late
        self.put_count = 0      # frames offered by the producer
        self.closed = False     # producer finished (end of file / stream lost)

    def put(self, item):
        """Add item; never waits. Returns the number of frames dropped by this call."""
        with self._cv:
            self.put_count += 1
            dropped = 0
            while len(self._q) >= self.maxsize:
                self._q.popleft()
                dropped += 1
            self.dropped += dropped
            self._q.append(item)
            self._cv.notify()
            return dropped

    def close(self):
        """No more frames will come; wakes a waiting consumer so it can finish."""
        with self._cv:
            self.closed = True
            self._cv.notify_all()

    def get(self, timeout=None):
        """Oldest kept item, or None once closed and empty (or on timeout)."""
        with self._cv:
            if not self._cv.wait_for(lambda: self._q or self.closed, timeout):
                return None
            return self._q.popleft() if self._q else None

    def __len__(self):
        with self._cv:
            return len(self._q)
