"""Front gate and header-checked uploads (service/gate.py, service/upload.py).

The gate is driven at the ASGI level with a counting receive(), so the tests can
prove the body is NOT read (not just that the status code is right). Upload bombs
are synthetic PNG headers that declare a huge size around no pixel data at all.
"""
import asyncio
import struct
import zlib

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
from service import upload                                        # noqa: E402
from service.gate import Gate                                     # noqa: E402

MAX = 1000


def call(gate_headers, chunks, method="POST"):
    """Run a Gate around an app that reads the whole body; (status, chunks read)."""
    read, sent = [], []

    async def receive():
        read.append(1)
        body = chunks[len(read) - 1] if len(read) <= len(chunks) else b""
        return {"type": "http.request", "body": body, "more_body": len(read) < len(chunks)}

    async def app(scope, rcv, snd):
        while (await rcv())["more_body"]:
            pass
        await snd({"type": "http.response.start", "status": 200, "headers": []})
        await snd({"type": "http.response.body", "body": b"ok"})

    async def send(m):
        sent.append(m)

    scope = {"type": "http", "method": method, "headers": gate_headers}
    asyncio.run(Gate(app, "k" * 8, MAX)(scope, receive, send))
    return sent[0]["status"], len(read)


def test_no_key_is_refused_without_reading_the_body():
    assert call([], [b"x" * 600] * 50) == (401, 0)
    assert call([(b"x-api-key", b"wrong")], [b"x"]) == (401, 0)


def test_declared_oversize_is_refused_without_reading_the_body():
    assert call([(b"x-api-key", b"k" * 8), (b"content-length", b"5000")], [b"x"]) == (413, 0)


def test_chunked_oversize_stops_at_the_limit():
    status, read = call([(b"x-api-key", b"k" * 8)], [b"x" * 600] * 50)
    assert status == 413 and read == 2                  # 1200 bytes > 1000: stop there


def test_small_body_and_get_pass():
    assert call([(b"x-api-key", b"k" * 8)], [b"x" * 600]) == (200, 1)
    assert call([], [b""], method="GET") == (200, 1)


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def png_header(w, h):
    """A 65-byte PNG declaring w x h with an empty IDAT: a decompression-bomb header."""
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b""))
            + chunk(b"IEND", b""))


@pytest.mark.parametrize("w,h", [(30000, 30000), (3000, 3000), (5000, 10)])
def test_bomb_header_is_refused_before_decoding(monkeypatch, w, h):
    def never(*a):
        raise AssertionError("pixels decoded before the size check")
    monkeypatch.setattr(upload.cv2, "imdecode", never)
    with pytest.raises(upload.HTTPException) as e:
        upload.decode_image(png_header(w, h))
    assert e.value.status_code == 413


def test_unlisted_format_and_garbage_are_400():
    tiff = cv2.imencode(".tiff", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
    for data in (tiff, b"not an image"):
        with pytest.raises(upload.HTTPException) as e:
            upload.decode_image(data)
        assert e.value.status_code == 400


def test_normal_png_decodes():
    img = np.full((48, 64, 3), 7, np.uint8)
    out = upload.decode_image(cv2.imencode(".png", img)[1].tobytes())
    assert out.shape == (48, 64, 3) and int(out[0, 0, 0]) == 7
