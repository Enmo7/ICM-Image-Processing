"""Bounded, deadline-limited coding: how the service stays up under load or abuse.

- At most `workers` codings run at once; when all are busy a request gets 503 at once
  with Retry-After (no unbounded queue that grows until memory runs out).
- Each coding has a deadline. Past it the CLIENT gets 503 + Retry-After, but the
  worker thread cannot be killed (Python has no safe thread cancellation and the
  entropy coder is C++), so its slot stays taken until it really ends. That is the
  point: a slow request may not free its slot early and let more work pile up than
  the machine can run. The pixel budget and the file tag keep such cases rare.
- ValueError from the codec is a client error (malformed, forged, over budget): 400.
"""
import asyncio

from fastapi import HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from .settings import MAX_UPLOAD


async def read_limited(f: UploadFile) -> bytes:
    """Upload bytes, refused (413) past MAX_UPLOAD without reading the rest."""
    data = await f.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, f"upload larger than {MAX_UPLOAD} bytes")
    return data


class CodingSlots:
    def __init__(self, workers: int, deadline_s: float, retry_after_s: int):
        self.sem = asyncio.Semaphore(workers)
        self.deadline_s, self.retry_after = deadline_s, str(retry_after_s)

    def unavailable(self, why: str) -> HTTPException:
        return HTTPException(503, why, headers={"Retry-After": self.retry_after})

    async def run(self, fn, *args):
        """fn(*args) in a worker thread, under the slot limit and the deadline."""
        if self.sem.locked():
            raise self.unavailable("busy, retry later")
        await self.sem.acquire()              # free slot: returns without waiting
        task = asyncio.ensure_future(run_in_threadpool(fn, *args))
        task.add_done_callback(self._finished)
        try:
            # shield: a deadline or a client disconnect must not "cancel" the wrapper
            # while the thread runs on; the slot is released only by _finished.
            return await asyncio.wait_for(asyncio.shield(task), self.deadline_s)
        except asyncio.TimeoutError:
            raise self.unavailable(f"coding exceeded the {self.deadline_s:g} s deadline")
        except ValueError as e:               # malformed input, not a server bug
            raise HTTPException(400, str(e))

    def _finished(self, task):
        self.sem.release()
        if not task.cancelled():
            task.exception()                  # mark retrieved: late errors are not logged
