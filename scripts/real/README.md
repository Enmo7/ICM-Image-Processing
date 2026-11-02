# scripts/real/ - the site videos

| File | Role |
| --- | --- |
| `videos.py` | The 7 unique clips and their short names; source folder from `--source` / `$ICM_REAL_VIDEOS` |
| `extract_frames.py` | 1 fps PNG frames + `manifest.json` with POSIX paths and 10-second bootstrap groups |
| `chunk_frames.py` | First frame of every one-second chunk, for the light detector at the encoder |
| `run_predicted_roi.sh` | The predicted-ROI study: video coding, frozen detectors, then evaluation |
| `box_coverage.py` | Share of labelled objects inside a protected box: explains the per-bin gains |

These frames are **evaluation data only**: never training data, never committed, never
published. Labels come from the frozen detector (`scripts/make_pseudo_gt.py`), which
means they cannot contain objects the detector missed on the reference; human labels
for ~100 frames are planned (see the review report).

```
.venv\Scripts\python scripts/real/extract_frames.py --fps 1 --segment 10
```
