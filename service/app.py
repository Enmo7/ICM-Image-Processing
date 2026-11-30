"""HTTP service around the production codec.

    ICM_API_KEY=... ICM_FILE_KEY=... uvicorn service.app:app --port 8000

POST /encode  image (+ quality; tau only if enabled) -> signed .icm, X-ICM-Level/-BPP
POST /decode  .icm file                              -> PNG
GET  /healthz  process alive                     -> {"status": "ok"}
GET  /readyz   golden round trip passed at start -> 200 ready, else 503

Hardening, each a deliberate choice (details in the module named):
- auth and body size BEFORE the body is read (gate.py): a POST without the key gets
  401 and one above MAX_BODY gets 413 without being stored; no key, no start.
- forged files: .icm files carry an HMAC tag under $ICM_FILE_KEY, checked before any
  entropy decoding; untagged v1 files are refused (icm/bitstream.py, icm/integrity.py).
- input limits: 20 MB uploads; 4096 px a side and 2.1 MP, read from the image header
  before decoding (upload.py) and from the .icm header in unpack.
- weights must match weights/codec/SHA256SUMS (icm/weights.py); load: at most
  $ICM_WORKERS codings, a deadline each, 503 + Retry-After (limits.py); adaptive (tau)
  off unless ICM_ENABLE_ADAPTIVE=1 (failed its val rule); no image logged or kept.
"""
import asyncio
import hmac
from contextlib import asynccontextmanager

import cv2
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from icm.machine_codec import MachineCodec

from . import settings as settings_module
from .gate import Gate
from .limits import CodingSlots, read_limited
from .readiness import Readiness
from .upload import decode_image

settings = settings_module.load()            # RuntimeError here = refuses to start
codec = MachineCodec(settings.weights, detector=settings.detector)
slots = CodingSlots(settings.workers, settings.deadline_s, settings.retry_after_s)
readiness = Readiness()


@asynccontextmanager
async def lifespan(_app):
    # In the background: /healthz answers at once, /readyz flips when the test ends.
    task = asyncio.create_task(run_in_threadpool(readiness.run, codec))
    yield
    await task                               # never leave a thread coding at shutdown


app = FastAPI(title="ICM small-object codec", version="2.0", lifespan=lifespan)
app.add_middleware(Gate, api_key=settings.api_key, max_body=settings_module.MAX_BODY)


def authorised(x_api_key: str = Header(default="")):
    if not hmac.compare_digest(x_api_key.encode(), settings.api_key.encode()):
        raise HTTPException(401, "missing or wrong X-API-Key")


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/readyz")
def readyz():
    ok = readiness.state == "ready"
    headers = {} if ok else {"Retry-After": slots.retry_after}
    return JSONResponse({"status": readiness.state}, 200 if ok else 503, headers)


@app.post("/encode", dependencies=[Depends(authorised)])
async def encode(image: UploadFile = File(...), tau: float | None = Form(None),
                 quality: int | None = Form(None)):
    if (tau is None) == (quality is None):
        raise HTTPException(422, "give exactly one of tau or quality")
    if not (quality is None or 1 <= quality <= 6) or not (tau is None or 0 <= tau <= 1):
        raise HTTPException(422, "quality must be 1..6, tau in [0, 1]")
    if tau is not None and not settings.adaptive:
        raise HTTPException(501, "adaptive mode disabled (failed its validation rule)")
    img = await run_in_threadpool(decode_image, await read_limited(image))
    h, w = img.shape[:2]
    if quality is not None:
        data, level = await slots.run(codec.encode, img, quality), quality
    else:
        if codec.detector_path is None:
            raise HTTPException(501, "no detector configured (ICM_DETECTOR)")
        data, info = await slots.run(codec.encode_adaptive, img, tau)
        level = info["level"]
    bpp = f"{8 * len(data) / (h * w):.5f}"
    return Response(data, media_type="application/octet-stream",
                    headers={"X-ICM-Level": str(level), "X-ICM-BPP": bpp})


@app.post("/decode", dependencies=[Depends(authorised)])
async def decode(file: UploadFile = File(...)):
    img = await slots.run(codec.decode, await read_limited(file))
    return Response(cv2.imencode(".png", img)[1].tobytes(), media_type="image/png")
