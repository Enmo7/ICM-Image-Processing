# service/ - the codec as an HTTP service

`app.py` wraps `icm/machine_codec.py` (the same code paths that produced the reported
numbers; `tests/test_bitstream.py` checks the deployed decoder is bit-identical to the
measured one). One concern per file:

| File | Concern |
| --- | --- |
| `app.py` | Routes: `/encode`, `/decode`, `/healthz`, `/readyz` |
| `gate.py` | API key and body size checked before the request body is read (401/413) |
| `upload.py` | Image size read from the header before decoding; PNG/JPEG/WebP/BMP only |
| `settings.py` | Environment variables, refusal to start without both secrets |
| `limits.py` | Upload cap, worker slots, per-request deadline, 503 + `Retry-After` |
| `readiness.py` | Golden round trip at start that gates `/readyz` |

## Run locally

```
python scripts/demo/export_weights.py                 # weights/codec/*.pth + SHA256SUMS
set ICM_API_KEY=change-me
set ICM_FILE_KEY=<at least 16 random characters>      # signs and checks .icm files
uvicorn service.app:app --port 8000
curl localhost:8000/readyz                            # 503 until the self test passes
curl -H "X-API-Key: change-me" -F image=@photo.jpg -F quality=3 localhost:8000/encode -o a.icm
curl -H "X-API-Key: change-me" -F file=@a.icm localhost:8000/decode -o a.png
```

The adaptive mode (`-F tau=0.9`) is off: the detector-checked level choice failed its
validation rule on COCO val (`RESULTS.md`). `ICM_ENABLE_ADAPTIVE=1` plus `ICM_DETECTOR`
turn it on for experiments only.

## The .icm v2 format and why it is signed

compressai's entropy decoder accepts a forged latent string (garbage or empty) without
an error and, when tried by hand, returned a different image on every call: it reads
past the string (`tests/test_forged_icm.py`). So every file now carries
HMAC-SHA256(`$ICM_FILE_KEY`, header + payload) and an 8-byte digest of the weights that
wrote it; the tag is checked before any field is trusted and before any entropy
decoding, the digest before the model runs. Consequences:

- files are bound to the key: rotating `ICM_FILE_KEY` makes older files unreadable;
- untagged v1 files (`ICM1`) are refused; `MachineCodec(allow_legacy=True)` reads
  them, for an operator's own archive only, never in the service;
- a file from other weights (another checkpoint) is refused instead of decoding wrong.

## What is and is not handled

| Concern | Handling |
| --- | --- |
| Authentication | `X-API-Key` vs `$ICM_API_KEY`, constant-time, checked by `gate.py` before the body is read (FastAPI itself parses and spools a multipart body before running dependencies); no key = refuses to start |
| Forged / corrupted `.icm` | HMAC tag under `$ICM_FILE_KEY` checked first; no key = refuses to start |
| Hostile input | whole request capped at 20 MB + 64 KB before it is read (declared or streamed size); 4096 px a side and 2.1 MP (H*W) read from the image header before decoding (decompression bombs) and from `.icm` headers |
| Weights | every checkpoint read once, hashed against `SHA256SUMS` and loaded from the same bytes; refused on mismatch. The manifest sits in the same untracked folder: this catches a wrong or partial copy, not someone who can write that folder |
| Overload | at most `$ICM_WORKERS` codings; others get 503 + `Retry-After` at once |
| Slow requests | `$ICM_DEADLINE_S` (600 s) per coding, then 503 + `Retry-After`; the slot stays held until the thread really ends |
| Readiness | `/readyz` 503 until a golden encode + two decodes are identical and >= 25 dB |
| Privacy | no image logged or kept; Starlette spools an upload above 1 MB to a temporary file that is deleted after the request |
| Not handled | TLS (reverse proxy), per-client rate limiting, GPU, multi-key auth, key rotation |

Speed (development machine, 40 torch threads, synthetic 1920x1080, 2026-11-30): 37-56 s
to encode and 134-149 s to decode at levels 1 and 6; two 1080p decodes at once (the default
2 workers) took 282 and 292 s each. This is a research codec, far from
real time at video rates; for live camera streams use the x265/NVENC ROI path instead.

## Container

`Dockerfile` at the repository root (not built on the development machine). It must
also pass `ICM_FILE_KEY` at run time, e.g. `docker run -e ICM_API_KEY=... -e ICM_FILE_KEY=...`.
