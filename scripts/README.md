# scripts/ - command-line steps

Each script is one step of the pipeline; run them from the project root with the venv's
Python after `pip install -e .[dev,detect]`.

| Script | Step |
| --- | --- |
| `real/extract_frames.py` | Real videos -> reference PNG frames + `data/real/manifest.json` |
| `coco/subset.py` | Seeded subset of COCO val2017 -> manifest + human ground truth |
| `make_pseudo_gt.py` | Frozen detector on reference frames -> COCO ground truth (with ignore band) |
| `codecs/jpeg.py` | JPEG (optionally downscaled) -> decoded frames + `bpp.json`, `extras.json` per setting |
| `detect_all.py` | Frozen detector on the reference and on every decoded setting not yet done |
| `evaluate_curves.py` | Rate-accuracy table per size bin + BD-rates with bootstrap intervals (95% and 98.3%); `--metrics` limits the BD-rates computed |
| `per_video.py` | The same accuracy per video, to see whether a finding holds across clips |
| `gpu_capped.py` | Runs another script with torch's GPU memory share capped (shared GPU) |
| `fixed_points.py` | From a summary: bpp needed for 90% of the reference AP, and AP at a fixed bpp |
| `report_tables.py` | From a summary: the Markdown tables pasted into RESULTS.md and the report (never retype numbers) |
| `codecs/x265.py`, `codecs/x265_roi.py` | HEVC anchor (QP or CRF) and the ROI oracle built from ground-truth boxes |
| `report/curve_figure.py`, `report/qualitative.py` | Figures of the milestone reports, from files already written (see `report/README.md`) |
| `analysis/where_bits_go.py`, `analysis/bits_table.py` | Where a learned codec spends its bits, per object size (see `analysis/README.md`) |

## Order on the real data

```
python scripts/real/extract_frames.py --fps 1 --segment 10
python scripts/make_pseudo_gt.py --weights W.pt --manifest data/real/manifest.json --out data/real/gt_T.json --classes 0
python scripts/codecs/jpeg.py --manifest data/real/manifest.json --results results/real
python scripts/detect_all.py --weights W.pt --gt data/real/gt_T.json --tag T --data data/real --results results/real
python scripts/evaluate_curves.py --gt data/real/gt_T.json --results results/real --tag T --anchor jpeg
```

The same five commands run on COCO with `data/coco/manifest_val500.json`,
`data/coco/gt_val500.json` and `results/coco` (see `coco/README.md`); there the ground
truth is human-made, so `make_pseudo_gt.py` is not used.

## Guards built into the steps

- `make_pseudo_gt.py` stores the detector settings (imgsz, conf, iou, max_det, seed,
  weights SHA-256) inside the ground truth; `detect_all.py` reuses them and refuses
  other weights unless `--force`.
- `detect_all.py` fails on a missing decoded frame instead of scoring a hole as a miss.
- Every output folder gets a `provenance*.json` (command, commit, versions, hashes).
- The detector's run on the *reference* frames (`results/<ds>/reference/none`) is the
  sanity check: AP against pseudo-labels must be 1.0; against human labels it is the
  ceiling every codec is compared with.
