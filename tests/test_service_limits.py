"""Service limits: forged and legacy files, pixel budget, adaptive switch, 503s.

Slow or busy coding is simulated (a sleeping decode, a semaphore that reports itself
locked) so the deadline and Retry-After are checked in about a second.
"""
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("compressai")
from icm import bitstream_v1                                      # noqa: E402
from service_client import KEY, png, started                      # noqa: E402


@pytest.fixture(scope="module")
def served():
    with started() as (module, client):
        yield module, client


def post_decode(client, data):
    return client.post("/decode", files={"file": data}, headers=KEY)


def test_legacy_and_forged_files_are_refused(served):
    _, client = served
    legacy = bitstream_v1.pack(0, 1, 64, 64, b"\x01\x02", b"\x03")
    r = post_decode(client, legacy)
    assert r.status_code == 400 and "legacy" in r.json()["detail"]
    good = client.post("/encode", files={"image": png()}, data={"quality": "1"},
                       headers=KEY).content
    forged = good[:-33] + bytes([good[-33] ^ 1]) + good[-32:]     # last payload byte
    r = post_decode(client, forged)
    assert r.status_code == 400 and "integrity" in r.json()["detail"]


def test_image_over_the_pixel_budget_is_refused(served):
    _, client = served
    r = client.post("/encode", files={"image": png(1500, 1500)}, data={"quality": "1"},
                    headers=KEY)
    assert r.status_code == 413


def test_adaptive_is_off_by_default(served):
    _, client = served
    r = client.post("/encode", files={"image": png()}, data={"tau": "0.9"}, headers=KEY)
    assert r.status_code == 501 and "disabled" in r.json()["detail"]


def test_adaptive_switch_turns_it_on():
    with started(ICM_ENABLE_ADAPTIVE="1") as (_, client):
        r = client.post("/encode", files={"image": png()}, data={"tau": "0.9"}, headers=KEY)
    assert r.status_code == 501 and "ICM_DETECTOR" in r.json()["detail"]   # now on


def test_busy_gives_503_with_retry_after(served, monkeypatch):
    module, client = served
    monkeypatch.setattr(module.slots.sem, "locked", lambda: True)
    r = post_decode(client, b"anything")
    assert r.status_code == 503 and r.headers["Retry-After"] == "10"


def test_deadline_gives_503_and_keeps_the_slot(served, monkeypatch):
    module, client = served

    def slow_decode(data):
        time.sleep(1.0)
        raise ValueError("late")

    monkeypatch.setattr(module.codec, "decode", slow_decode)
    monkeypatch.setattr(module.slots, "deadline_s", 0.2)
    free_before = module.slots.sem._value
    t = time.time()
    r = post_decode(client, b"anything")
    assert r.status_code == 503 and "deadline" in r.json()["detail"]
    assert r.headers["Retry-After"] == "10" and time.time() - t < 0.9
    assert module.slots.sem._value == free_before - 1             # still held
    time.sleep(1.2)
    assert module.slots.sem._value == free_before                 # freed at the end


def test_oversize_upload_is_refused_before_auth_or_storage(served):
    module, client = served
    big = b"\0" * (module.settings_module.MAX_BODY + 1)
    assert post_decode(client, big).status_code == 413                    # with key
    r = client.post("/decode", files={"file": big})                       # no key
    assert r.status_code == 401
