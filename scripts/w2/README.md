# scripts/w2/ - week 2: edge ROI vs plain NVENC on 10 fixed cameras, idle gate, viewing

Decision rules: `rules/video_w2.yaml` (committed 7b75cd3 before any run; never edited).
Results (numbers only, tracked): `results/w2/`. Everything with pixels stays under
`data/` (git-ignored): `data/w2/` (encodes, sampled frames, labels, raw judge outputs)
and `data/compare_w2/` (the viewing folder). Tracked files name videos by **alias only**;
the alias -> file map is `data/w2_sources.local.json` (local, git-ignored).
Per-frame detections (`results/w2/**/dets_*.json`) and pseudo-labels (`results/w2/labels/`) are
~350 MB, so they stay local (git-ignored); every decision file names what it read.

## Run order (from the repo root)

```
.venv/Scripts/python scripts/w2/encode_all.py        # 1. all arms, all CQs (resumable)
.venv/Scripts/python scripts/w2/frames.py            # 2. sampled source frames + manifests
bash scripts/w2/labels.sh                             # 3. pseudo-labels (4 judges/tags)
.venv/Scripts/python scripts/w2/judge.py --aliases A B ...   # 4. judges on every arm
.venv/Scripts/python scripts/w2/merge.py             # 5. results/w2/<codec>/<cq>/...
.venv/Scripts/python scripts/w2/checks.py            # 6. determinism + plain shortcut
.venv/Scripts/python scripts/w2/align_check.py       #    frame alignment of judged frames
bash scripts/w2/run_eval.sh                           # 7. curves, BD, LOVO, decisions
# 7b. diagnosis (after the curves; not a rule input) -> results/w2/q1_diagnosis.txt
.venv/Scripts/python scripts/w2/keep_cover.py --tag yolo11m_person
.venv/Scripts/python scripts/w2/enc_recall.py --config 640:0.25 --config 960:0.25 --config 1280:0.25 --config 1280:0.10
.venv/Scripts/python scripts/w2/hold_cover.py --tag yolo11m_person   # review: cost of the box hold
.venv/Scripts/python scripts/w2/align_check.py --mode roi            # review: ROI arm alignment
.venv/Scripts/python scripts/w2/view_encode.py       # 8. viewing folder
.venv/Scripts/python scripts/w2/judge.py --view --aliases A B ...
.venv/Scripts/python scripts/w2/view_make.py
.venv/Scripts/python scripts/w2/view_summary.py
.venv/Scripts/python scripts/w2/view_readme.py
```

## Files

| File | Role |
| --- | --- |
| `sources.py` | The 10 aliases, cuts (public whole, Hikvision first 180 s), arms and CQ grids, paths |
| `jobs.py`, `plain.py` | Encode jobs: `edge.offline` per smoothing arm; plain NVENC from one ffmpeg process |
| `encode_all.py` | Job pool (NVENC session cap 8), det job first per video, resumable |
| `packets.py` | Size of every coded frame (ffmpeg framecrc; no ffprobe in the venv) |
| `sampling.py` | 1 frame/s indices, 10-s bootstrap groups, GOP-mean rate per frame, switch windows |
| `frames.py` | Sampled source frames exactly as the encoder received them; manifests |
| `labels.sh` | Pseudo-labels with week 1's `make_pseudo_gt.py` (score >= 0.5, 0.25-0.5 ignore) |
| `judges.py` | Judge weights, label tags, which judge serves which tag |
| `decoded.py` | Frame-exact decode of an arm's sampled frames (packet count + selection asserted) |
| `judge.py` | YOLO11m / YOLO26m / hardhat on every arm, per video, resumable |
| `merge.py` | Week-1 results layout (`bpp.json`, `dets_<tag>.json`) + `rates.json` |
| `run_eval.sh` | `evaluate_curves.py`, `loco_bd.py`, subsets, recall after switches, decisions |
| `subset.py` | BD-rate / AP on a subset of videos (Hikvision; vehicles public vs Hikvision) |
| `recall_switch.py` | q2: person recall in the 2 s after each idle -> active switch |
| `rules_w2.py`, `decide.py` | q1 / q2 rules as pure functions (tested); decision files |
| `summaries.py` | Reads a curves study: its JSON, or its flushed printout until the JSON exists (tested) |
| `keep_cover.py` | Diagnosis (after q1's curves, no rule input): judge persons inside / outside the encoder's keep map, encoder recall, ROI vs plain recall |
| `enc_recall.py` | Diagnosis: the encoder detector (yolo26s) at other imgsz / conf on the sampled source frames: keep-map coverage of the judge's persons |
| `hold_cover.py` | Review: judged frames vs detection frames (on the public clips every judged frame is a detection frame) and the coverage lost with boxes one detection older |
| `budget.py`, `redo_plain.sh` | NVENC session budget of the encode pool; plain arm re-coded through the pipe where the shortcut was not byte-identical |
| `report.py` | Per-video rates, AP, idle fraction, Hikvision native rate (report only) |
| `plot.py` | `results/w2/curves_w2.png`: the three arms' curves (persons, both judges) |
| `checks.py`, `align_check.py` | Determinism, plain shortcut identity, frame alignment (n vs n - 1 and n + 1, plain or ROI arm) |
| `view_encode.py`, `view_make.py`, `view_summary.py`, `view_readme.py` | Viewing folder |

## Conventions (fixed before the runs; all as week 1 unless said)

- **Encoder side**: `edge/offline.py` = the live pipeline's picture path (same keep map,
  same GPU smoothing, same NVENC settings, 10-s GOP) with yolo26s run synchronously on
  every N = round(0.5 s x fps) frames and no wall clock: two runs give identical bytes
  (checked: `results/w2/checks.txt`). Boxes are cached per video, so every arm of a video
  uses the same detections. Idle gate: `edge/idle.py`. N is Python's `round`: 15 at
  30 / 29.97 fps, 11 at 22.25 fps, and 12 at 25 fps (12.5 rounds to even), i.e. every
  0.48 s on the Hikvision clips.
- **Bytes**: elementary HEVC stream (= payload), whole clip. Rate of a judged frame = the
  mean frame size of its GOP over its pixels (week 1, `scripts/real/stream_rates.py`).
- **Judged frames**: every round(fps)-th decoded frame from frame 0; frame n of an arm is
  frame n of the source (asserted twice, and checked by PSNR in `align_check.py`).
  Found in review: with N = round(0.5 s x fps), every judged frame of the 7 public clips
  is a detection frame (fresh boxes, no hold); only the Hikvision frames (N 12, stride
  25) see held boxes. The arms are therefore judged on ROI's best-case frames there
  (`hold_cover.py`): a bias in favour of ROI. Week-2 q3 uses the same sampling.
- **AP**: `icm` (pycocotools), size bins of `icm/sizes.py`; "AP_small" is icm's small bin
  (16^2-32^2 px, tiny excluded), as in week 1's rules.
- **Statistics**: paired cluster bootstrap over 10-s groups, 2000 draws, seed 0
  (`evaluate_curves.py`); leave-one-video-out with `scripts/real/loco_bd.py`.
- **q2 recall**: see `recall_switch.py` (defined there before it first ran).

## q3: ROI with a 1280-px encoder detector (`rules/video_w2_q3.yaml`, 72a32e3)

Arms A (yolo26s, conf 0.25), B (yolo11s, conf 0.25), C (yolo26s, conf 0.10), all at
imgsz 1280, ROI CQ 26-42, same videos, cuts, N and NVENC settings as q1; the plain
anchor is q1's `w2_plain` (same files, same sampled frames). Codecs in `results/w2`:
`w2_q3A`, `w2_q3B`, `w2_q3C`; streams in `data/w2/enc/<alias>/q3{A,B,C}/`.

```
.venv/Scripts/python scripts/w2/q3_encode.py         # 1. 30 jobs (video x arm), VRAM-gated
.venv/Scripts/python scripts/w2/q3_check.py          #    determinism (pub_reus, arm A)
.venv/Scripts/python scripts/w2/q3_align.py --codec w2_q3A   #    frame alignment (also B, C)
.venv/Scripts/python scripts/w2/judge.py --aliases ... --codecs w2_q3A w2_q3B w2_q3C
.venv/Scripts/python scripts/w2/q3_merge.py          # 2. results layout + q3_rates.json
bash scripts/w2/run_eval_q3.sh                        # 3. curves, LOVO, subsets, decision
.venv/Scripts/python scripts/w2/q3_cover.py --tag yolo11m_person   # report only
.venv/Scripts/python scripts/w2/q3_bytes.py ; .venv/Scripts/python scripts/w2/q3_latency.py
.venv/Scripts/python scripts/w2/q3_view.py           # viewing files (data/compare_w2)
# holdout (report only, point estimate): the 3 live camera recordings
.venv/Scripts/python scripts/w2/q3_holdout_src.py
W2_SET=holdout .venv/Scripts/python scripts/w2/q3_encode.py --arms w2_q3A
W2_SET=holdout .venv/Scripts/python scripts/w2/q3_holdout_plain.py
bash scripts/w2/q3_holdout.sh
```

| File | Role |
| --- | --- |
| `q3_arms.py` | The three arms (weights, imgsz, conf), primary / other judge, paths, edge.offline argv, done-ness |
| `q3_encode.py` | Job pool: 5 NVENC sessions per job, a start only while the shared card has VRAM room |
| `q3_check.py` | Second independent run of one arm, md5 of every stream and of the box cache |
| `q3_merge.py` | Like `merge.py` but only the codecs asked for (q1 files and `rates.json` untouched) |
| `run_eval_q3.sh` | One process per (judge, arm, metric) bootstrap, in parallel; LOVO; subsets |
| `rules_q3.py`, `decide_q3.py` | The q3 rule as pure functions (tested); `q3_decision.txt` |
| `q3_cover.py`, `q3_bytes.py`, `q3_latency.py` | Report only: keep-map coverage by size and kept share per arm; bytes vs plain at equal CQ; detector latency at 1280, batch 1/2/4 |
| `q3_align.py` | Review: align_check.py's n-1 / n / n+1 PSNR test on a q3 arm's streams (kept area) |
| `q3_view.py` | Viewing: ROI-1280 CQ 38, plain at its rate, 4-panel side by side |
| `q3_holdout_src.py`, `q3_holdout_plain.py`, `q3_holdout.sh` | Holdout: join 2 x 5-min segments per camera, plain grid, frames / labels / judges / point BD-rate |

- `W2_SET=holdout` switches `sources.py` to the holdout (aliases cam102 / cam402 /
  cam502, `data/w2h/`, `results/w2/holdout/`); every other script runs unchanged on it.
- 98.3% intervals (B and C): `icm/bootstrap.py` also returns `ci983` = percentiles
  0.83 / 99.17 of the same 2000 draws (1 - 0.05/3, Bonferroni over 3 arms).

## Real-time E1 timing (`rules/video_w2.yaml` realtime_e1_week2)

```
bash scripts/w2/e1_timing.sh NAME -- <edge.multi_cli args>       # one run + nvidia-smi log
.venv/Scripts/python scripts/w2/e1_screen.py --profile plain --res hik --ks 1 2 4 6 8 --cpu-decode
.venv/Scripts/python scripts/w2/cam_native_rate.py --cams 102 402 502 --seconds 120
.venv/Scripts/python scripts/w2/kill_reader.py --run NAME --channel 402   # live reconnect
.venv/Scripts/python scripts/w2/e1_report.py [--short] NAME ...   # text for realtime_e1.txt
```

| File | Role |
| --- | --- |
| `e1_timing.sh` | One `edge.multi_cli` run with nvidia-smi samples (5 s) and the card's compute processes at start, in `data/camera/out/NAME/` |
| `e1_screen.py` | 2-min runs with K growing (profiles plain = one ffmpeg per stream, relay = plain via Python, roi); goes on past a VRAM failure, stops at the first real-time failure |
| `e1_report.py` | Blocks / one-liners of named runs, every number from their `run.json` and `nvsmi.csv`; plain runs also show ffmpeg's dup_frames ("n/r" for runs before the 2026-12-02 review) |
| `cam_native_rate.py` | Native bitrate of NVR channels: `-c copy` elementary stream counted on a pipe (nothing stored), `results/w2/live_native_rate.json` |
| `kill_reader.py` | Kills OUR ffmpeg reader of one channel during a live run (never the NVR); command line matched in memory, never printed |

Results: `results/w2/realtime_e1.txt` (the run names in it point to `data/camera/out/`).

## Status (2026-12-01)

- q1: **DROP ROI** (`results/w2/q1_decision.txt`); q2: idle gate not adopted
  (`results/w2/q2_decision.txt`). Helmets: 24 confident helmet labels on the Hikvision
  frames (< 30), so the helmet criterion is not applied and the hardhat judge was not
  run on the arms.
- Why ROI lost (diagnosis, `results/w2/q1_diagnosis.txt`): the encoder's detector runs
  at imgsz 640; it leaves 15 % of the judge's persons (42 % of medium, 64 % of small)
  outside the keep map, and those are blurred away. At imgsz 1280 the same yolo26s
  covers 99 % of them. Candidate for a NEW pre-registered rule, not a change of q1.
- Review (2026-12-01): the earlier claim "the hold between detections costs nothing"
  was wrong (the judged public frames are all detection frames); with boxes one
  detection older, coverage drops 0.846 -> 0.815 (`results/w2/hold_cover_yolo11m_person.txt`).
  The `evaluate_curves.py` runs for the report-only bins are no longer running and no
  `summary_*.json` was written: the decisions read the printouts (AP_all / AP_small
  lines complete), rounded to 0.1 %.
- q3 (`results/w2/q3_decision.txt`): **DROP, no arm passes**; the default profile stays
  plain hevc_nvenc. The 1280-px detector fixes coverage (judge persons inside the keep
  map 0.846 -> 0.989 for arm A, small 0.356 -> 0.948, `q3_cover_yolo11m_person.txt`)
  and takes persons AP_all from +147.2 % (q1) to -1.8 % (A) / +4.4 % (B) / -8.1 % (C),
  but no arm reaches -10 %, AP_small stays worse than plain (+24.1 / +17.8 / +14.1 %)
  and the Hikvision subset is positive for every arm (+18.4 / +24.0 / +15.9 %).
  Covered persons still lose detail: among the small persons INSIDE arm A's keep map
  the judge finds 0.595 on the ROI frames vs 0.920 on plain (columns roi|cov, pl|cov
  of the same file, added in review; 0.564 vs 0.900 is over all small persons,
  covered or not). 289 small boxes over 1 frame/s, many of them the same people.
  Holdout (report only): arm A -27.7 % (YOLO11m) pooled on the 3 recordings, but cam102
  has no person label (its frames move the pooled rate and add no true positive) and
  cam502 holds 1276 of the 1351 labels; each camera alone: cam402 +10.0 %, cam502
  -9.1 % (YOLO26m: +15.7 %, -13.8 %), in `holdout/q3_holdout_loco_*.txt`.
  Determinism re-checked at 1280 px: 6 of 6 files identical (`q3_checks.txt`).
  Frame alignment of the q3 streams (review): `q3_align.py` -> `q3_align_w2_q3{A,B,C}.txt`.
- `decide.py` and `plot.py` read the curves printouts (`q*_curves_*.txt`) while
  `evaluate_curves.py` is still bootstrapping the report-only bins; once its
  `summary_*.json` exists they read that instead (same numbers, unrounded).

## Pilot v1: plain NVENC vs the camera's own stream (`rules/pilot_v1.yaml`, 7ca6697)

Data: the 4 NVR main streams (cam101/201/401/501, HEVC 1920x1080 25 fps) recorded
2026-12-02 by stream copy, `data/camera/pilot/main<ch>_<seg>.mkv`, 10-min segments.
dev = `_00 _01` (minutes 0-20), test = `_04 _05` (minutes 40-60). `W2_SET=pilot` with
`PILOT_SPLIT=dev|test` switches `sources.py` to `data/pilot/<split>/` and
`results/pilot/<split>/`; one "video" = one segment (alias `cam101_04`: a 20-min 1080p
video would hold ~7.5 GB of sampled frames in RAM while judging), bootstrap groups 1 min
(`GROUP_S`), arm `w2_plain` only, grid CQ 30-44 or `PILOT_CQS`. Statistics: cluster
bootstrap over 1-min groups within a camera, 2000 draws, seed 0.

```
W2_SET=pilot PILOT_SPLIT=dev .venv/Scripts/python scripts/w2/pilot_encode.py   # 1. CQ grid
bash scripts/w2/pilot_eval.sh dev                                              # 2. labels .. AP
.venv/Scripts/python scripts/w2/pilot_decide.py choose      # 3. results/pilot/choice.txt
# only now the test segments:
W2_SET=pilot PILOT_SPLIT=test PILOT_CQS=<c-2>,<c>,<c+2> .venv/Scripts/python scripts/w2/pilot_encode.py
PILOT_CQS=<c-2>,<c>,<c+2> bash scripts/w2/pilot_eval.sh test
.venv/Scripts/python scripts/w2/pilot_decide.py claim       # 4. results/pilot/claim.txt
.venv/Scripts/python scripts/w2/pilot_report.py             # 5. results/pilot/report.txt
bash scripts/w2/e1_timing.sh pilot_live -- --cams 101 201 401 501 --no-roi --cq <c> --seconds 600
.venv/Scripts/python scripts/w2/pilot_live.py               # 6. results/pilot/live.txt
```

| File | Role |
| --- | --- |
| `pilot_encode.py` | Waits until a segment is final, writes the alias map, `edge.offline` plain arm, all CQs of a video from one decode |
| `pilot_eval.sh` | `frames.py`, labels (`make_pseudo_gt.py`, both judges), PNGs deleted after, `judge.py`, `q3_merge.py`, camera bytes, ratios, AP per (judge, CQ) in parallel |
| `pilot_camera.py` | Camera side: recording remuxed to an elementary HEVC stream, every packet's size and key flag, count = frames we coded (asserted); native keyframe interval and rate |
| `pilot_bytes.py` | Pure: framecrc key flags, 1-min groups, pooled ratio of sums with a bootstrap over groups, per-camera ratio (tested) |
| `pilot_ratio.py` | Pooled bytes ratio ours / camera per CQ with its 95% interval, per camera, kbit/s |
| `pilot_ap.py` | AP_all / AP_small of one (judge, CQ) with 95% intervals, label counts, per-camera AP |
| `rules_pilot.py`, `pilot_decide.py` | `choose_on_dev` / `claim_on_test` as pure functions (tested); `choice.txt` (+ `choice.json`), `claim.txt` |
| `pilot_report.py`, `pilot_live.py` | Report only: native rate and keyframe interval, whole curves, per-camera ratio / AP, label counts; the live check's E1 block (`e1_report.py`) and live vs native rate |

Status (2026-12-02): dev chose **CQ 44** (the top of the grid; every CQ had YOLO11m
AP_all >= 0.95; 0 small-person labels, so the small criterion did not apply;
`results/pilot/choice.txt`). Test: **no claim** (`results/pilot/claim.txt`): bytes ratio
0.0240 [0.0215, 0.0268] but YOLO11m AP_all 0.9390 [0.9206, 0.9542] < 0.95. CQ 42 on test
(0.9578) is report only and cannot replace the pre-registered choice. Live check at
CQ 44 (`results/pilot/live.txt`): E1 not passed (3 ffmpeg drop_frames per stream,
p95 0.45 s, CPU 2.4 %). The edge default CQ is unchanged (claim did not hold).

## Pilot v2: CQ 40 fixed, a fresh hour (`rules/pilot_v2.yaml`, 377017e)

Data: a NEW stream-copy recording of the same 4 main streams, 2026-12-02 14:07-15:08,
`data/camera/pilot2/main<ch>_<seg>.mkv`, all six 10-min segments are test (the rule fixes
CQ 40; no choice on this hour). `PILOT_SPLIT=v2` switches `sources.py` to
`data/camera/pilot2/` (recordings), `data/pilot2/` (private) and `results/pilot2/test/`;
everything else as v1 (plain arm, judges, 1-min groups, 2000 draws, seed 0).

```
W2_SET=pilot PILOT_SPLIT=v2 PILOT_CQS=38,40,42 .venv/Scripts/python scripts/w2/pilot_encode.py
PILOT_CQS=38,40,42 bash scripts/w2/pilot_eval.sh v2       # labels in parts .. AP
.venv/Scripts/python scripts/w2/pilot2_decide.py         # results/pilot2/claim.txt
.venv/Scripts/python scripts/w2/pilot_report.py v2       # results/pilot2/report.txt
.venv/Scripts/python scripts/w2/pilot2_replay.py --before pilot2_replay_v1code --after pilot2_replay_fixed
.venv/Scripts/python scripts/w2/pilot2_native.py test    # may the NVR serve 8 connections?
bash scripts/w2/e1_timing.sh pilot2_live -- --cams 101 201 401 501 --no-roi --cq 40 --seconds 600
.venv/Scripts/python scripts/w2/pilot2_live.py           # results/pilot2/live.txt
.venv/Scripts/python scripts/w2/pilot_plot.py           # figures/m3_pilot.png (talk slides)
```

| File | Role |
| --- | --- |
| `pilot2_parts.py`, `pilot2_labels.py` | 24 videos' PNGs (~43 GB) do not fit on F:, so manifest first (final ids), then PNGs + both judges' labels one recording segment at a time, PNGs deleted, parts merged (pure merge tested) |
| `pilot2_decide.py` | The rule's claim at the fixed CQ 40 (`claim_on_test(v2=True)`), every number copied from a named file |
| `pilot2_payload.py` | HEVC payload (elementary stream bytes, frames) of Matroska files: our live segments joined, or a native copy |
| `pilot2_replay.py` | Proof of the v1 drop fix: the v1 recordings replayed through the live plain path with v1's code and the fixed code; frames, drops, payload rate vs the offline encode of the same frames, identical leading frames |
| `pilot2_native.py` | NVR connection test (4 copies, a 5th, then 8) and stream copies of the 4 main streams (same minutes, or before/after) |
| `pilot2_live.py` | Live verdict: E1 block and live payload vs the native copies |
| `public_vs_source.py` | Street webcams: plain NVENC vs the source clip (report only, already-seen data) -> `results/w2/public_vs_source.txt` |

Status (2026-12-06): **v1 live drops fixed.** Cause: the NVR stamps its 25-fps streams
~0.03 % fast (15000 frames span 599.83 s); the plain path's constant-rate output then
drops one decoded frame every ~140 s. Fix: `edge/plaintime.py` (input `-r fps`, stamps
regenerated at i / fps). Replay of v1's recordings through the live path
(`results/pilot2/replay.txt`): v1 code 14997/15000 frames, 3 drops per stream (as v1
live); fixed 15000/15000, 0 drops, coded frames identical up to v1's first drop. Live CQ 40
on the 4 main streams (`results/pilot2/live.txt`): **E1 passed** (0 drops, p95 0.13 s, CPU
2.4 %, own VRAM 584 MiB); live payload / native 0.060-0.062 (native copied before and
after: the NVR refused 8 connections). v1's live rate being 2-3x the offline rate:
same encoder settings; the offline BGR round trip codes ~10-16 % fewer bytes than the live
yuv420p path, Matroska adds ~4.5 kbit/s, the rest is other minutes
(`results/pilot2/pixel_path.txt`).
Claim (2026-12-06, `results/pilot2/claim.txt`): **no claim**. CQ 40 over the 60-min hour:
bytes ratio 0.0564 [0.0518, 0.0612] (every camera < 0.08) but YOLO11m persons AP_all
0.9304 [0.9215, 0.9390] < 0.95 (YOLO26m 0.9389 >= 0.93 met; 0 small-person labels).
Report only (`results/pilot2/report.txt`): CQ 38 gives 0.9498 (still just < 0.95) at
ratio 0.0766; the afternoon hour is busier than v1's morning (19799 person labels;
cam101 and cam501 lose most, 0.926 / 0.917 at CQ 40). The edge default CQ is unchanged.
