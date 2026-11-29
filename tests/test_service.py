"""The HTTP service (service/app.py): auth, limits, errors, and one real round trip."""
import importlib
import os

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("compressai")
from fastapi.testclient import TestClient                    # noqa: E402

KEY = {"X-API-Key": "test-key"}


@pytest.fixture(scope="module")
def client():
    os.environ["ICM_API_KEY"] = "test-key"
    os.environ.pop("ICM_DETECTOR", None)
    import service.app as app_module
    importlib.reload(app_module)
    app_module.codec.model_name = "cheng2020_mse"        # needs no local checkpoints
    return TestClient(app_module.app)


def png(h=64, w=80):
    img = (np.random.default_rng(1).random((h, w, 3)) * 255).astype(np.uint8)
    return cv2.imencode(".png", img)[1].tobytes()


def test_health_needs_no_key(client):
    assert client.get("/healthz").json() == {"status": "ok"}


def test_post_without_key_is_refused(client):
    r = client.post("/encode", files={"image": png()}, data={"quality": "1"})
    assert r.status_code == 401
    r = client.post("/encode", files={"image": png()}, data={"quality": "1"},
                    headers={"X-API-Key": "wrong"})
    assert r.status_code == 401


def test_bad_parameters_are_refused(client):
    assert client.post("/encode", files={"image": png()}, headers=KEY).status_code == 422
    r = client.post("/encode", files={"image": png()}, data={"quality": "9"}, headers=KEY)
    assert r.status_code == 422
    r = client.post("/encode", files={"image": png()}, data={"tau": "0.9"}, headers=KEY)
    assert r.status_code == 501                           # no detector configured


def test_garbage_is_a_client_error(client):
    r = client.post("/encode", files={"image": b"not an image"}, data={"quality": "1"},
                    headers=KEY)
    assert r.status_code == 400
    assert client.post("/decode", files={"file": b"ICM1junk"}, headers=KEY).status_code == 400


def test_round_trip_over_http(client):
    r = client.post("/encode", files={"image": png()}, data={"quality": "1"}, headers=KEY)
    assert r.status_code == 200 and r.headers["X-ICM-Level"] == "1"
    d = client.post("/decode", files={"file": r.content}, headers=KEY)
    assert d.status_code == 200
    img = cv2.imdecode(np.frombuffer(d.content, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (64, 80, 3)


def test_service_refuses_to_start_without_a_key():
    import service.app as app_module
    os.environ.pop("ICM_API_KEY")
    try:
        with pytest.raises(RuntimeError):
            importlib.reload(app_module)
    finally:
        os.environ["ICM_API_KEY"] = "test-key"
        importlib.reload(app_module)
