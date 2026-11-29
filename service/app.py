"""HTTP service around the production codec.

    ICM_API_KEY=... ICM_DETECTOR=weights/yolo11m.pt uvicorn service.app:app --port 8000

POST /encode  image file (+ form field tau, or quality)  -> .icm bytes
              headers X-ICM-Level, X-ICM-BPP
POST /decode  .icm file                                  -> PNG
GET  /healthz                                            -> {"status": "ok"}

Hardening, each a deliberate choice:
- auth: every POST needs header X-API-Key equal to $ICM_API_KEY, compared in constant
  time; if the variable is unset the service refuses to start (no open default).
- input limits: uploads over MAX_UPLOAD bytes are refused before decoding; images are
  decoded with OpenCV and refused above 4096 px a side (bitstream.MAX_SIDE), which caps
  the codec's memory; malformed .icm files fail in bitstream.unpack (400, not 500).
- load: coding is CPU-bound and slow (seconds), so at most $ICM_WORKERS requests code
  at once; the others get 503 at once instead of piling up (no unbounded queue).
- nothing is written to disk and no image is logged.
"""
import asyncio
import hmac
import os

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from icm.bitstream import MAX_SIDE
from icm.machine_codec import MachineCodec

MAX_UPLOAD = 20 * 1024 * 1024
API_KEY = os.environ.get("ICM_API_KEY") or ""
if not API_KEY:
    raise RuntimeError("set ICM_API_KEY: the service never runs without authentication")
codec = MachineCodec(os.environ.get("ICM_WEIGHTS", "weights/codec"),
                     detector=os.environ.get("ICM_DETECTOR"))
slots = asyncio.Semaphore(int(os.environ.get("ICM_WORKERS", "2")))
app = FastAPI(title="ICM small-object codec", version="1.0")


def authorised(x_api_key: str = Header(default="")):
    if not hmac.compare_digest(x_api_key.encode(), API_KEY.encode()):
        raise HTTPException(401, "missing or wrong X-API-Key")


async def read_limited(f: UploadFile) -> bytes:
    data = await f.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, f"upload larger than {MAX_UPLOAD} bytes")
    return data


async def run_coding(fn, *args):
    """Run CPU-heavy coding off the event loop, refusing when every slot is busy."""
    if slots.locked():
        raise HTTPException(503, "busy, retry later")
    async with slots:
        try:
            return await run_in_threadpool(fn, *args)
        except ValueError as e:                     # malformed input, not a server bug
            raise HTTPException(400, str(e))


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.post("/encode", dependencies=[Depends(authorised)])
async def encode(image: UploadFile = File(...), tau: float | None = Form(None),
                 quality: int | None = Form(None)):
    if (tau is None) == (quality is None):
        raise HTTPException(422, "give exactly one of tau or quality")
    if quality is not None and not 1 <= quality <= 6:
        raise HTTPException(422, "quality must be 1..6")
    if tau is not None and not 0.0 <= tau <= 1.0:
        raise HTTPException(422, "tau must be in [0, 1]")
    img = cv2.imdecode(np.frombuffer(await read_limited(image), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "not a readable image")
    if max(img.shape[:2]) > MAX_SIDE:
        raise HTTPException(413, f"image larger than {MAX_SIDE} px a side")
    if quality is not None:
        data, level = await run_coding(codec.encode, img, quality), quality
    else:
        if codec.detector_path is None:
            raise HTTPException(501, "no detector configured (ICM_DETECTOR)")
        data, info = await run_coding(codec.encode_adaptive, img, tau)
        level = info["level"]
    bpp = 8 * len(data) / (img.shape[0] * img.shape[1])
    return Response(data, media_type="application/octet-stream",
                    headers={"X-ICM-Level": str(level), "X-ICM-BPP": f"{bpp:.5f}"})


@app.post("/decode", dependencies=[Depends(authorised)])
async def decode(file: UploadFile = File(...)):
    img = await run_coding(codec.decode, await read_limited(file))
    return Response(cv2.imencode(".png", img)[1].tobytes(), media_type="image/png")
