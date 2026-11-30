"""Shared set-up of the service tests: start service/app.py with test secrets.

Not a test module (no test_ prefix): test_service*.py import `started` and `png`.
The app reads its environment at import, so each start reloads the module with the
given variables and restores the previous environment afterwards, so one test file's
settings (e.g. ICM_ENABLE_ADAPTIVE) never leak into another. The serving model is
switched to the MSE one, which needs no local checkpoints. Synthetic images only.
"""
import importlib
import os
from contextlib import contextmanager

import cv2
import numpy as np

KEY = {"X-API-Key": "test-key"}
ENV = {"ICM_API_KEY": "test-key", "ICM_FILE_KEY": "test-file-key-0123456789"}


@contextmanager
def environment(**env):
    """Set (str) or unset (None) variables for the duration of the block."""
    old = {k: os.environ.get(k) for k in env}
    try:
        for k, v in env.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        yield
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


@contextmanager
def started(**env):
    """(app module, TestClient) with startup (the golden self test) run."""
    from fastapi.testclient import TestClient
    with environment(**{**ENV, "ICM_DETECTOR": None, **env}):
        import service.app as module
        importlib.reload(module)
    module.codec.model_name = "cheng2020_mse"
    with TestClient(module.app) as client:
        yield module, client


def png(h=64, w=80):
    img = (np.random.default_rng(1).random((h, w, 3)) * 255).astype(np.uint8)
    return cv2.imencode(".png", img)[1].tobytes()
