# service/ - the codec as an HTTP service

`app.py` wraps `icm/machine_codec.py` (the same code paths that produced the reported
numbers; `tests/test_bitstream.py` checks the deployed decoder is bit-identical to the
measured one).

## Run locally

```
python scripts/demo/export_weights.py                       # weights/codec/*.pth
set ICM_API_KEY=change-me
set ICM_DETECTOR=F:/New Try Uniface/yolo11m.pt              # needed for tau (adaptive)
uvicorn service.app:app --port 8000
curl -H "X-API-Key: change-me" -F image=@photo.jpg -F tau=0.9 localhost:8000/encode -o a.icm
curl -H "X-API-Key: change-me" -F file=@a.icm localhost:8000/decode -o a.png
```

## Container

`Dockerfile` at the repository root: CPU torch, non-root user, weights checked against
`SHA256SUMS` at build time, health check on `/healthz`. Not built on the development
machine (Docker is not installed there): build and run it once before relying on it.

## What is and is not handled

| Concern | Handling |
| --- | --- |
| Authentication | `X-API-Key` vs `$ICM_API_KEY`, constant-time; no key set = refuses to start |
| Hostile input | upload cap 20 MB, image cap 4096 px a side, `.icm` header fully validated before decoding |
| Overload | at most `$ICM_WORKERS` codings at once, others get 503 immediately |
| Privacy | nothing written to disk, no image logged |
| Not handled | TLS (put a reverse proxy in front), rate limiting per client, GPU, multi-key auth |

Speed (one CPU core, 640x480): about 6 s to encode and 12 s to decode one level;
the adaptive encoder tries levels from 1 up, so it costs 1-6 encode+decode+detect
rounds. This is a research codec, not a real-time one; see the report's runtime column.
