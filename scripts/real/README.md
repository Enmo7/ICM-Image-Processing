# scripts/real/ - the site videos

| File | Role |
| --- | --- |
| `videos.py` | The 7 unique clips and their short names; source folder from `--source` / `$ICM_REAL_VIDEOS` |
| `extract_frames.py` | 1 fps PNG frames + `manifest.json` with POSIX paths and 10-second bootstrap groups |
| `chunk_frames.py` | First frame of every one-second chunk, for the light detector at the encoder |
| `run_predicted_roi.sh` | The predicted-ROI study: video coding, frozen detectors, then evaluation |
| `box_coverage.py` | Share of labelled objects inside a protected box: explains the per-bin gains |
| `loco_bd.py` | Leave-one-clip-out BD-rates (rule `change1_long_gop`: negative in >= 5 of 7) |
| `stream_rates.py` | Whole-stream kbit/s and keyframe share of video runs, each GOP counted once |
| `run_long_gop.sh` | Long-GOP study (rules/video_v2.yaml change 1): 1-s vs 10-s GOP, ROI d6-b6, frozen detectors, BD-rates |
| `gop_harness_check.py` | Checks the long-GOP harness: ten separate 1-s x265 runs vs one live-style run (keyint 30) vs one 10-s run, same ROI pieces; bytes and PSNR at the sampled frames |

These frames are **evaluation data only**: never training data, never committed, never
published. Labels come from the frozen detector (`scripts/make_pseudo_gt.py`), which
means they cannot contain objects the detector missed on the reference; human labels
for ~100 frames are planned (see the review report).

```
.venv\Scripts\python scripts/real/extract_frames.py --fps 1 --segment 10
```
