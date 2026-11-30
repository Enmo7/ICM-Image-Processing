"""Service configuration, read once from the environment at start.

Two secrets, both required, neither with a default (a default secret is a public one):
    ICM_API_KEY     clients send it as X-API-Key on every POST
    ICM_FILE_KEY    signs and checks .icm files (icm/integrity.py), >= 16 characters
Tunables:
    ICM_WEIGHTS          weights folder with SHA256SUMS            (weights/codec)
    ICM_DETECTOR         detector .pt, only for the adaptive mode  (unset)
    ICM_ENABLE_ADAPTIVE  "1" turns the tau mode on                 (off)
    ICM_WORKERS          codings at once, others get 503           (2)
    ICM_DEADLINE_S       per-request coding deadline, seconds      (600)
    ICM_RETRY_AFTER_S    Retry-After sent with every 503           (10)
Why adaptive is off by default: the detector-checked level choice failed its
validation rule on COCO val (RESULTS.md), so it is not a measured, defended method.
Why 600 s: a synthetic 1920x1080 image (the largest the 2.1 MP budget admits) took
37-56 s to encode and 134-149 s to decode ALONE on the development machine (40 torch
threads, 2026-11-30, other jobs on the machine). With the default 2 workers, two such
decodes at once took 282 and 292 s (review, scratchpad conc.py): the first 300 s
default would have timed out healthy requests under ordinary load. 600 s is about 2x
that; a stuck coding still stops holding the client.
"""
import os
from dataclasses import dataclass

from icm.integrity import key_from_env

MAX_UPLOAD = 20 * 1024 * 1024
MAX_BODY = MAX_UPLOAD + 64 * 1024     # whole request: one upload + multipart framing


@dataclass(frozen=True)
class Settings:
    api_key: str
    weights: str
    detector: str | None
    adaptive: bool
    workers: int
    deadline_s: float
    retry_after_s: int


def load() -> Settings:
    """Settings from the environment; RuntimeError (service does not start) if unsafe."""
    api_key = os.environ.get("ICM_API_KEY") or ""
    if not api_key:
        raise RuntimeError("set ICM_API_KEY: the service never runs without authentication")
    key_from_env(required=True)          # fail at start, not at the first request
    s = Settings(
        api_key=api_key,
        weights=os.environ.get("ICM_WEIGHTS", "weights/codec"),
        detector=os.environ.get("ICM_DETECTOR") or None,
        adaptive=os.environ.get("ICM_ENABLE_ADAPTIVE") == "1",
        workers=int(os.environ.get("ICM_WORKERS", "2")),
        deadline_s=float(os.environ.get("ICM_DEADLINE_S", "600")),
        retry_after_s=int(os.environ.get("ICM_RETRY_AFTER_S", "10")))
    if s.workers < 1 or s.deadline_s <= 0 or s.retry_after_s < 0:   # 0 workers = all 503
        raise RuntimeError("ICM_WORKERS >= 1, ICM_DEADLINE_S > 0, ICM_RETRY_AFTER_S >= 0")
    return s
