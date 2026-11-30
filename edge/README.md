# edge/ - real-time ROI video pipeline for one site camera

Goal: fewer bytes per second from a fixed site camera **and** keep up in real time on
one shared GPU, without losing the people the downstream detector must see.

```
camera (RTSP) or file -re ──► ffmpeg NVDEC ──► DropQueue ──► YOLO every 0.5 s (thread)
                                (raw BGR pipe)  (never blocks)        │ newest boxes
                                                                      ▼
          data/camera/out/<run>/seg_*.mkv + .json  ◄── hevc_nvenc ◄── GPU smoothing
          (2-s Matroska segments, 10-s GOP, constant quality)         outside people
```

| File | Role |
| --- | --- |
| `camera.py` | Reads `ICM_CAMERA_URL` from `config/camera.local.env`; `mask()` hides user:password |
| `cli.py` | Command line, defaults, and the settings block of `run.json` / sidecars |
| `run.py` | Main loop: smooth + write; unknown boxes -> frame sent sharp (fail open) |
| `ingest.py` | Probe (rate = tbr, masked errors) and the decoder process (NVDEC, RTSP/TCP, `-re`) |
| `dropqueue.py` | Bounded queue that drops the oldest frame and counts it instead of blocking |
| `detect.py` | YOLO thread: persons every Nth frame; failures recorded, stale boxes -> None |
| `boxes.py` | Keep map: person boxes + margin; large persons keep the head band sharp, body half |
| `smooth.py` | GPU (torch) background smoothing through the keep map; VRAM cap |
| `encode.py` | hevc_nvenc settings and the segmenting encoder (Matroska default, MPEG-TS option) |
| `segments.py` | Segment-close watcher: sidecar (boxes, wall-clock times), close->written latency |
| `metrics.py`, `gpumem.py` | Percentiles, own-process GPU memory and CPU, end-of-run summary |
| `roi_probe.py` | Test: does hevc_nvenc honour ffmpeg `addroi`? (it does not) |
| `baselines.py` | Same replayed input: hevc_nvenc without ROI, libx265 1-s GOP |
| `agreement.py`, `match.py` | Judge detector on original vs decoded frames: matched recall, IoU 0.5 |

## Run

```
.venv/Scripts/python -m edge.run --camera --name day1             # live camera
.venv/Scripts/python -m edge.run --file CLIP --loop --seconds 180 --cq 38 --name test
.venv/Scripts/python -m edge.baselines --clip CLIP --cq 44 --x265-crfs --out data/camera/out/b44
.venv/Scripts/python -m edge.agreement --clip CLIP --test edge=data/camera/out/test \
    b=data/camera/out/b44/nvenc_noroi_cq44.hevc --judge "F:/New Try Uniface/yolo11m.pt" \
    weights/yolo26m.pt --out data/camera/out/agree.json
```

## Why smoothing, not encoder ROI

`roi_probe.py` (20 s, CQ/QP 30): hevc_nvenc gave identical bytes with and without a
whole-frame `addroi` of +0.5 / -0.5 (vbr, vbr + spatial AQ, constqp), while the libx265
control moved -81.9 % / +2194.7 %. So the background texture is removed before NVENC.

## Measurements (2026-11-30, replayed WhatsApp clip, NOT the camera)

Input: `Rig_wide_view` (1024x576, '29.97 fps, 30 tbr', H.264 905 kbit/s), looped to
180 s (5400 frames) with `-re`; YOLO11m at the encoder, detection every 15 frames.

**Bytes are compared as HEVC payload** (segments remuxed to an elementary stream), since
the baselines are elementary streams. The first runs wrote MPEG-TS, whose overhead was
+15.2 % (CQ 30) and +37.2 % (CQ 38) over the payload; that made the ROI look worse
than it is. Matroska segments cost +1.0 % / +2.6 %, so they are now the default.

| Stream (180 s) | payload kbit/s | shipped kbit/s | kept YOLO11m | kept YOLO26m |
| --- | --- | --- | --- | --- |
| hevc_nvenc no ROI, CQ 30 / 34 / 38 | 1301.2 / 787.2 / 441.2 | - | 423 each | 443 each |
| hevc_nvenc no ROI, CQ 42 | 222.5 | - | 423 / 423 | 441 / 443 |
| hevc_nvenc no ROI, CQ 44 | 153.5 | - | 418 / 423 | 435 / 443 |
| hevc_nvenc no ROI, CQ 46 | 107.1 | - | 414 / 423 | 433 / 443 |
| edge ROI CQ 30, TS (`rig_wide_180s_v3`) | 461.9 | 532.0 | 422 / 423 | 440 / 443 |
| edge ROI CQ 38, TS (`rig_wide_180s_cq38`) | 170.7 | 234.2 | 421 / 423 | 439 / 443 |
| edge ROI CQ 30, mkv (`rig_wide_180s_rev_cq30`) | 458.9 | 463.3 | 422 / 423 | 440 / 443 |
| edge ROI CQ 38, mkv (`rig_wide_180s_rev_cq38`) | 169.7 | 174.1 | 421 / 423 | 439 / 443 |

Kept: judge's conf >= 0.5 persons on the original matched at IoU 0.5, 180 frames (1/s).

Reading: at equal CQ smoothing removes 64.5 % (CQ 30) and 61.3 % (CQ 38) of NVENC's
payload. At equal payload rate the gain is small and not shown: ROI CQ 38 (169.7)
keeps 439 / 443 (YOLO26m), between plain CQ 44 (153.5 kbit/s, 435) and CQ 42 (222.5,
441). The recall check is near saturation on this clip; it needs the camera's footage,
far/small people and helmets to decide. libx265 1-s GOP: 919.3 (CRF 28) / 495.4
(CRF 32) kbit/s, encoded at only 0.6x / 2.5x real time on the CPU.

Real time (Matroska runs): 0 of 5400 frames dropped, in / out 30.0 / 30.0 fps,
close->written p50 0.099 s / p95 0.116 s (CQ 38), detection p50 / p95 33 / 40 ms, own
GPU memory peak 605 MiB, CPU ~1.1 % of 80 cores. The other program's GPU load was
lower than in the first runs (detection p95 126-194 ms then), so this is not a stress
test. With detection inside the frame loop, 51 frames were dropped (486-ms detections).

## Safety and privacy

- Unknown boxes (no detection yet, a detection failed, boxes older than `--max-age-s`)
  -> the frame is sent sharp: a missed worker is never blurred because YOLO died.
  `run.json` counts `unsmoothed` frames and lists `detect_errors`; `ended` says why the
  run stopped (end of input, 30 s stall, encoder died, Ctrl-C).
- The camera URL is never printed: settings and ffmpeg's stderr go through `mask()`,
  and a probe timeout (whose message holds the command line) is re-raised masked.
  It does appear in the ffmpeg command line, visible to local process listings.
- All output is under `data/` (git-ignored). Tests use synthetic arrays only.

## Limits known now

- Camera unreachable from here (TCP 554 timed out): all numbers are from one re-encoded
  clip. YOLO11m is both the encoder detector and a judge.
- No reconnect: if the RTSP stream drops the run ends (`ended`). Media time assumes a
  constant rate; sidecars carry `unix_s` (wall clock) for time lookups.
