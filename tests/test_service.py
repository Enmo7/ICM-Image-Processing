"""The HTTP service (service/app.py): auth, parameters, readiness, one real round trip."""
import importlib
import time

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("compressai")
from service_client import ENV, KEY, environment, png, started   # noqa: E402


@pytest.fixture(scope="module")
def client():
    with started() as (_, c):
        yield c


def test_health_needs_no_key(client):
    assert client.get("/healthz").json() == {"status": "ok"}


def test_ready_after_the_golden_round_trip(client):
    deadline = time.time() + 120
    while (r := client.get("/readyz")).json()["status"] == "pending":
        assert r.status_code == 503 and "Retry-After" in r.headers
        assert time.time() < deadline, "self test did not finish"
        time.sleep(0.2)
    assert r.status_code == 200 and r.json() == {"status": "ready"}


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


def test_garbage_is_a_client_error(client):
    r = client.post("/encode", files={"image": b"not an image"}, data={"quality": "1"},
                    headers=KEY)
    assert r.status_code == 400
    assert client.post("/decode", files={"file": b"ICM2junk"}, headers=KEY).status_code == 400


def test_round_trip_over_http(client):
    r = client.post("/encode", files={"image": png()}, data={"quality": "1"}, headers=KEY)
    assert r.status_code == 200 and r.headers["X-ICM-Level"] == "1"
    assert r.content[:4] == b"ICM2"
    d = client.post("/decode", files={"file": r.content}, headers=KEY)
    assert d.status_code == 200
    img = cv2.imdecode(np.frombuffer(d.content, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (64, 80, 3)


@pytest.mark.parametrize("missing", ["ICM_API_KEY", "ICM_FILE_KEY"])
def test_service_refuses_to_start_without_a_secret(missing):
    import service.app as app_module
    try:
        with environment(**{**ENV, missing: None}):
            with pytest.raises(RuntimeError, match=missing):
                importlib.reload(app_module)
        with environment(**{**ENV, "ICM_FILE_KEY": "too-short"}):
            with pytest.raises(RuntimeError, match="at least"):
                importlib.reload(app_module)
    finally:
        with environment(**ENV):
            importlib.reload(app_module)
