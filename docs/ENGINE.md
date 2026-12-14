# The engine: how to run it and connect it to other projects

Arabic version: [ENGINE_ar.md](ENGINE_ar.md). Numbers below come from `RESULTS.md`.

## 1. What the engine is

| Part | What it does | Status |
| --- | --- | --- |
| `edge/` (video) | Reads camera streams (RTSP) or files, re-encodes them on the GPU (`hevc_nvenc`, constant quality, keyframe every 10 s), writes 2-s `.mkv` segments + one `.json` per segment | **Production path**: real time, tested on the 4 NVR main streams |
| `icm/` + `service/` (images) | Learned still-image codec fine-tuned for YOLO11m, `.icm` files, HTTP service | Research codec: seconds per image, not for video |

The video engine needs no detector (plain profile, `--no-roi`). Week 2 showed that
detector-guided smoothing costs more bits than it saves.

## 2. Setup (once)

1. NVIDIA GPU with NVENC (tested on an RTX 5060 8 GB). ffmpeg comes with the Python env
   (`imageio-ffmpeg`); nothing else to install.
2. Python env: `python -m venv .venv` then `.venv/Scripts/pip install -r requirements.txt`.
3. Camera address, local only (gitignored), in `config/camera.local.env`:
   `ICM_CAMERA_URL=rtsp://USER:PASSWORD@NVR_IP:554/Streaming/Channels/101`
   The other channels are derived from it (`--cams 201 401 501`). Passwords never appear
   in logs or outputs (`edge/camera.py mask()`).

## 3. Run

**Your own video files, fast** (whole files, ~15x real time for 1080p; one `.mp4` each):
`.venv/Scripts/python -m edge.files_cli MY_FOLDER_OR_FILES --cq 38 --out data/compressed`
It prints size before/after per file. **Live cameras** (or files paced like a camera):

```
# 4 main streams, live, until Ctrl-C (Ctrl-C flushes every encoder cleanly)
.venv/Scripts/python -m edge.multi_cli --no-roi --cams 101 201 401 501 --cq 38 --keep-hours 72 --name site
# same, 10 minutes, then stop and write run.json (useful as a health check)
.venv/Scripts/python -m edge.multi_cli --no-roi --cams 101 201 401 501 --cq 38 --seconds 600 --name check
# local files at real speed (tests, demos)
.venv/Scripts/python -m edge.multi_cli --no-roi --files a.mp4 b.mp4 --cq 38 --seconds 120 --name demo
```
Other useful flags: `--urls URL ...` (any RTSP/HTTP stream), `--gop-s 10`, `--seg-s 2`,
`--stall-s 30` (silent input -> reconnect), `--out DIR`.
**Always pass `--no-roi` and `--cq`**: the code defaults are the old ROI profile and CQ 30.

## 4. Choosing `--cq` (higher = smaller file, less detail)

Measured on the 4 site main streams (hour 2 unless stated; persons, AP vs the camera's
own frames):

| CQ | Size vs camera | Person AP (YOLO11m) |
| --- | --- | --- |
| 30 | 30% (hour 1, quieter) | 0.990 (hour 1) |
| 38 | 7.7% | 0.950 |
| 40 | 5.6% | 0.930 |
| 42 | 4.3% | 0.919 |

CQ 38 is our suggested start. This is **not a guarantee**: our pre-registered bar (AP 0.95
on a new hour) was not met at CQ 40/44, and a busy hour scores lower than a quiet one. No
small (distant) persons were in view on these cameras; for far-away people use a lower CQ.

## 5. Output

```
data/camera/out/<name>/
  run.json                  whole run: E1 verdict, drops, latency, CPU, GPU memory
  <stream>/seg_00000.mkv    2-s HEVC segment (plays in VLC / ffplay)
  <stream>/seg_00000.json   written right AFTER its .mkv is closed: start_s, end_s,
                            frames [first, last], unix_s [first, last], bytes, gaps
  <stream>/run.json         per stream: frames in/out, dropped, input_lag_s, kbit/s
```
Disk: 4 site cameras at CQ 40 wrote about 1.1 Mbit/s in total, about 12 GB per day.
**Old segments are kept unless you say otherwise.** Add `--keep-hours 72` (delete finished
segments older than 3 days) and/or `--max-gb 100` (keep the run under 100 GB) to the live
command; a thread checks every 10 minutes. Only `seg_*.mkv/.ts` with their `.json` are
deleted, never the segment being written nor the newest one of a camera. For a run started
without them, or from a scheduled task:
```
.venv/Scripts/python -m edge.retention_cli data/camera/out/site --keep-hours 72 --dry-run
.venv/Scripts/python -m edge.retention_cli data/camera/out/site --keep-hours 72 --every-min 10
```

## 6. Connecting it to another project

**A. Read the segment folder (simplest, no code change).** A segment is complete once its
`.json` exists. Any program can poll for new sidecars and open the `.mkv`:

```python
import json, time
from pathlib import Path
seen = set()
while True:
    for side in sorted(Path("data/camera/out/site").glob("*/seg_*.json")):
        if side not in seen:
            seen.add(side)
            meta = json.loads(side.read_text())
            video = side.with_suffix(".mkv")       # e.g. cv2.VideoCapture(str(video))
            print(side.parent.name, meta["start_s"], meta["bytes"], video)
    time.sleep(1)
```
`unix_s` gives wall-clock time, so a detection in a segment maps to a real time.

**B. Start it from another program** as a subprocess (`subprocess.Popen([... "-m",
"edge.multi_cli", ...])`); stop it with Ctrl-C / `CTRL_BREAK_EVENT` so segments are flushed.

**C. Still images** (not video): `uvicorn service.app:app` gives `/encode` and `/decode`
over HTTP; see `service/README.md`.

## 7. Limits and troubleshooting

- GPU: up to 9 x 1080p or 8 x 2592x1520 streams within 1.4 GB (NVENC session limit 12).
- `RTSP 500` / refused: the NVR's connection limit is shared with other programs (Uniface).
- `input_lag_s` growing, run `valid: false`: the source sends fewer frames than it reports
  (NVR sub-streams say 25 fps, send ~20). Use main streams.
- `dropped > 0`: should not happen since `edge/plaintime.py`; report it with `run.json`.
  More detail: `edge/README.md`.
