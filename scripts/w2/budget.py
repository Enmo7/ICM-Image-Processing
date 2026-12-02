"""A counter of NVENC sessions shared by the encode pool's threads (encode_all.py).

This GeForce opened 10 hevc_nvenc sessions at once and refused the 11th (2026-11-30),
and another engineer may hold some, so our jobs together stay under a fixed budget.
A job takes ALL of its sessions in one step: taken one by one, two multi-output jobs
(5 encoders each) could each hold half of the budget and wait for ever.
"""
import threading


class Budget:
    def __init__(self, n):
        self.free, self.cv = n, threading.Condition()

    def take(self, k):
        """Block until k sessions are free, then hold them."""
        with self.cv:
            self.cv.wait_for(lambda: self.free >= k)
            self.free -= k

    def give(self, k):
        with self.cv:
            self.free += k
            self.cv.notify_all()
