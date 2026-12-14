# edge/ - real-time ROI video pipeline: one site camera, or K streams in one process

Goal: fewer bytes per second from fixed site cameras **and** keep up in real time on
one shared GPU, without losing the people the downstream detector must see.

```
camera (RTSP) or file -re ──► ffmpeg NVDEC ──► DropQueue ──► YOLO every 0.5 s (thread)
                                (raw pipe)     (never blocks)        │ newest boxes
                                                                     ▼
          data/camera/out/<run>/seg_*.mkv + .json  ◄── hevc_nvenc ◄── GPU smoothing
          (2-s Matroska segments, 10-s GOP, constant quality)         outside people
```
Multi-stream (`multi.py`): K copies of this chain (own decoder, queue, smoother, encoder,
sidecars) in one process, ONE detector batching every stream's newest frame each 0.5 s.
Since week 2 dropped the ROI (results/w2/q1, q3 decisions) the DEFAULT profile is plain
(`--no-roi`): no detector, no smoothing, and since 2026-12-02 one ffmpeg process per stream
(`plainproc.py`: file/camera -> CPU decode -> hevc_nvenc -> segments), because relaying raw
frames through Python capped K (below). `edge.multi_cli` decodes on the CPU by default
(`--nvdec` for NVDEC: a second CUDA context per stream, +200-280 MiB, and it fell behind first).

| File | Role |
| --- | --- |
| `camera.py` | Reads `ICM_CAMERA_URL` from `config/camera.local.env`; `mask()` hides user:password; `channel_url()` swaps the NVR channel |
| `cli.py`, `run.py` | Single stream: command line / main loop; unknown boxes -> frame sent sharp |
| `ingest.py` | Probe (rate = tbr, masked errors), decoder command (NVDEC, RTSP/TCP, `-re`) |
| `dropqueue.py` | Bounded queue that drops the oldest frame and counts it instead of blocking |
| `detect.py` | YOLO thread (single stream); `pick_weights` (yolo26s first) |
| `boxes.py` | Keep map: person boxes + margin; large persons keep the head band sharp, body half |
| `smooth.py`, `smooth420.py` | GPU background smoothing in BGR / in I420 (half the pipe bytes); VRAM cap |
| `encode.py`, `segments.py` | hevc_nvenc segmenting encoder; sidecars, close->written, reconnect gaps |
| `metrics.py`, `gpumem.py` | Percentiles, own-process GPU memory and CPU, end-of-run summary |
| `roi_probe.py`, `baselines.py` | Does NVENC honour `addroi`? (no); plain NVENC / libx265 baselines |
| `agreement.py`, `match.py` | Judge detector on original vs decoded frames: matched recall, IoU 0.5 |
| `multi_cli.py`, `multi.py` | Multi-stream command line (aliases, copies, offsets, `--clip-s`) / start, wait, stop, write |
| `multi_sources.py` | Stream ids: aliases, files, URLs, `--camera`, `--cams 102 402` (NVR channels via `camera.channel_url`) |
| `nodetect.py` | Plain profile (`--no-roi`): no detector, no smoother, no torch CUDA context |
| `plainproc.py`, `plainstream.py`, `plainstats.py` | Plain profile path: ONE ffmpeg per stream (decode -> hevc_nvenc -> segments, no frame through Python), progress -> `SourceClock`, restarts, run.json keys |
| `plaintime.py` | Plain path input stamps regenerated (`-r fps` before `-i`): the NVR's slightly fast stamps made the constant-rate output drop ~1 frame per 140 s (pilot v1 live: 3 per stream in 10 min); now every decoded frame is coded once |
| `clipcut.py` | Every looped file loops a video-only stream copy, cut to `--clip-s` (`data/camera/cuts/<alias>_first180s.mkv`, or `<alias>_video.mkv` without a limit): looping the original .mp4 (audio track) dropped a frame at some wraps |
| `streams.py`, `streamio.py`, `loopinput.py` | One stream's loop; pipe, seek (looped: rotated concat list stream-copied once into a .mkv, then looped), redact |
| `batchdetect.py` | Shared detector: one batched YOLO call per period; per-stream fail-open views |
| `reconnect.py`, `resilient.py`, `killtest.py`, `breakers.py` | Backoff, retry, one gap per outage, stall watchdog; real kill tests |
| `multi_metrics.py`, `multi_report.py`, `nvenc_count.py` | Per-stream + aggregate run.json, E1 flags, text, NVENC sessions |
| `offline.py`, `offline_cli.py`, `offline_io.py`, `offline_multi.py` | Offline deterministic mode for rate-accuracy curves (below) |
| `files_cli.py` | Your own video files, compressed fast with the same NVENC settings (`python -m edge.files_cli FOLDER --cq 38`); size before/after |
| `retention.py`, `retention_cli.py` | Deletes the oldest finished segments (sidecar present) by age (`--keep-hours`) and/or total size (`--max-gb`); never the open or newest segment of a stream; `multi_cli` runs it in a thread every 10 min |
| `idle.py` | Idle gate: no person for >= 2 s of media -> background x16 instead of x8 |

## Offline deterministic mode (week 2 curves, `scripts/w2/`)

`python -m edge.offline --file CLIP --out DIR --arm roi:cq30,cq38 --arm idle:cq38
--arm plain:cq38 [--boxes CACHE.json]`: the same keep map, GPU smoothing and NVENC
settings as `run.py`, but no `-re`, no drop queue and no wall clock: yolo26s runs
synchronously on every N = round(0.5 s x fps) frames and its boxes hold from that frame
on (the live pipeline's ideal, zero detection lag). Every decoded frame is coded once
(`-fps_mode passthrough`), to elementary `.hevc` (= payload bytes). Two separate runs on
pub_bkk11 gave identical boxes and identical bytes (`results/w2/checks.txt`). `idle`
= ROI + the idle gate of `idle.py` (media time; unknown boxes count as a person).
`--weights W.pt --imgsz 1280 --conf 0.10` change only the encoder detector (defaults:
yolo26s, 640, 0.25, as q1); q3 (`rules/video_w2_q3.yaml`) codes its arms this way.

## Run

```
.venv/Scripts/python -m edge.run --file CLIP --loop --seconds 180 --cq 38 --name test
.venv/Scripts/python -m edge.multi_cli --no-roi --alias hik_sos1 hik_sos2 hik_exit --loop --clip-s 180 --offset-s 37 --seconds 600 --name k3
.venv/Scripts/python -m edge.multi_cli --no-roi --cams 102 402 502 --seconds 600 --name live   # NVR sub-streams
bash scripts/w2/e1_timing.sh NAME -- <multi_cli args>     # + nvidia-smi log (scripts/w2/README.md)
.venv/Scripts/python -m edge.killtest --mode server --alias pub_bkk11 --name kt   # or decoder / stall
```
Aliases in `data/w2_sources.local.json`; output `data/camera/out/<name>/<sid>/` + aggregate.

## Multi-stream: what is measured (rules/video_w2.yaml realtime_e1_week2)

Per stream: frames in/out, `dropped` + `drop_events`, in/out fps, `input_lag_s`, container
kbit/s, close->written p50/p95, `smooth_ms` / `write_ms` p50/p95/max (GPU smoothing vs NVENC
wait), detection latency, `unsmoothed`, `reconnects`, `gaps`, `ended`. Aggregate: detector
batch ms + overruns, CPU % of the machine (python + ffmpeg children), own VRAM peak (Windows
counter, python + every ffmpeg), torch peak, card idle/peak, NVENC sessions (ours = K; card
peak includes other programs). `e1`: zero_drops, p95_close_ok (every stream), cpu_ok (<= 60
%), vram_ok (1.5 GB strictly = 1430.5 MiB; `vram_ok_gib_reading` 1536), `valid` (time limit
reached, every input <= 2 s behind the source clock: with `-re` a starved reader makes
ffmpeg wait, so 0 drops alone would pass a run that fell behind; the first guard, 98 % of
the rate, allowed 12 s in 600 s), `pass` (all and >= 600 s). Shorter runs are smoke only.

Plain path (`plainproc.py`): no frame reaches Python; a slow pipeline shows as `input_lag_s`
(the `valid` guard). `dropped` = ffmpeg's own `drop_frames` and `dup_frames` = frames it
repeated: the segment muxer makes the output constant-rate (review 2026-12-02: the NVR
sub-streams probe as 25 fps but send 20 fps, so ~20 % of the encoded live frames were
duplicates; runs before that review did not record these counters). Since pilot v2
(`plaintime.py`) the decoder input is re-stamped at i / fps, so both stay 0 by construction
and they remain only as a check; a source sending fewer frames than it probes as now
shows as a growing `input_lag_s` (run invalid) instead of duplicates.
close->written is measured against
the source clock (frame i due at t0 + i/fps, t0 from ffmpeg's 0.1-s progress lines), which is
stricter than the relay's push time (~0.5-0.7 s on looped files vs 0.1-0.2 s); smoothing,
write and detector fields are None.

Reconnect: a live input that ends, fails or is silent `--stall-s` (30 s) restarts after 1,
2, 4 ... 30 s (reset after 10 s healthy) and never ends the run; one outage = one gap in the
sidecar holding it. Files end at end of input unless `--reconnect-files` (resume where it
stopped). Stored errors go through `mask()`.

## Measured 2026-12-02: E1 timing (`results/w2/realtime_e1.txt`; card shared with Uniface)

10-min runs, CQ 30, CPU decode; own VRAM = our python + ffmpeg (Windows counter); cap 1430.5 MiB.

| Profile, streams | Max K (cap) | Own VRAM | CPU | p95 close->written | Without the cap |
| --- | --- | --- | --- | --- | --- |
| plain, 1 x hik_sos2 (first 180 s) | 1 = E1 pass | 176 MiB | 0.7 % | 0.61 s | - |
| plain, 1080p (6 public clips) | **9** | 1314 MiB | 4.5 % | 0.69 s | 12 (NVENC session limit 12) |
| plain, 2592x1520 (3 Hikvision) | **8** | 1411 MiB | 7.5 % | 0.58 s | 10 (12: NVENC at 100 %) |
| roi yolo26s 640 (report only), 1080p | 2 (4 fails: 618 drops) | 850 MiB | 2.0 % | 0.12 s | - |
| roi yolo26s 640 (report only), 2592x1520 | 2 | 946 MiB | 4.0 % | 0.15 s | - |
| plain, live NVR sub-streams 102/402/502 | 3 (NVR limit), 1 reconnect | 329 MiB | 0.3 % | 0.23 s | - |

0 drops and input lag <= 0.6 s in every passing run. Per stream: ~146 MiB (1080p) / ~176 MiB
(2592x1520) with CPU decode; 349 / 456 MiB with NVDEC. Fixes found by these runs (all in the
results file with the failing run): NVDEC -> CPU decode default; plain without the Python
relay (8 x 1080p and 6 x 2592x1520 fell behind at ~1 GB/s of raw frames through Python);
`clipcut.py` (an ffconcat outpoint stalled the loop at 180 s; a looped .avi died at its wrap
in one ffmpeg); live segment times start at the first frame (RTSP first pts ~1.08 s).
ROI fails earlier because detector, smoothing and K relays share one Python process.
Live: our reader killed -> loss seen 0.16 s, frames back 2.67 s later, one gap. At CQ 30 the
plain output is larger than the source on the Hikvision exports (5.3-6.5 vs ~3.15 Mbit/s)
and on 2 of 3 sub-streams (55 / 46 vs 29 / 25 kbit/s): CQ 30 is a default, not a tuned point.

## Measured 2026-11-30 (smoke only, not E1; the card was shared with other jobs)

- killtest, pub_bkk11, 50 s: live TCP source down 8 s -> loss seen 0.58 s, 2 attempts, frames
  back 15.0 s after the kill (live input probes ~5 s on reconnect), one gap; our decoder
  killed -> back 1.6 s, 0 drops; decoder frozen 10 s, `--stall-s 4` -> restart after 5.4 s.
- K=2 (hik_sos1 + pub_bkk11), 30 s, light load: 0 drops, in/out 25.01/25.01, 30.03/30.03
  fps, p95 close->written 0.16 / 0.12 s, batch p50/p95 96/142 ms, own VRAM 1264 MiB, CPU 3.9 %.
  Heavy load (8-10 NVENC sessions): batches 4.6-6.8 s -> boxes stale -> frames sent sharp
  (fail open), inputs 12-22 fps: `valid` false. GPU contention, not our CPU, breaks real time.
- Review fix: `-ss` + `-stream_loop` starved a copy ~45 s after its wrap (loopinput.py). Review 2026-12-02: looping the concat list itself dropped ~1 s of frames at every lap (ffmpeg drop_frames); the list is now remuxed once and the file looped.

## Why smoothing, not encoder ROI; week 1

`roi_probe.py`: hevc_nvenc ignores `addroi` (identical bytes; libx265 moved -81.9 % /
+2194.7 %), so the background texture is removed before NVENC. Week-1 numbers: RESULTS.md
(edge section); Matroska costs +1-3 % over the payload, MPEG-TS +15-37 %.

## Safety, privacy, limits

- Unknown boxes (none yet, a failed batch, older than `--max-age-s`) -> the frame is sent
  sharp and counted in `unsmoothed`: a missed worker is never blurred because YOLO died.
- Camera URL never printed/stored unmasked (it is in the ffmpeg command line). Output only
  under `data/` (git-ignored); ids, stored `source` and decoder errors are aliases
  (`<hik_sos1>`, streamio.redact); only `input.ffconcat` holds a path. Tests are synthetic.
- Camera: 2026-11-30 unreachable; 2026-12-02 the NVR answers for sub-streams 102/402/502
  (`--cams`, URL built from `ICM_CAMERA_URL` by `camera.channel_url`, never printed; main
  streams refused while Uniface holds the NVR's connections). A source down at START fails
  the probe. After a gap use `unix_s`; plain-path sidecars do not list gaps (run.json does).
- Cut files (`data/camera/cuts/`) and `input.ffconcat` are local only; cuts are named by alias.
