# icm/ - evaluation library

Everything needed to turn "detections on decoded images + bits per pixel" into
rate-accuracy curves, BD-rates and confidence intervals, per object size.

| File | Role |
| --- | --- |
| `sizes.py` | Size bins: tiny < 16², small 16²–32², coco_small < 32², medium, large; half-open, matched to pycocotools |
| `categories.py` | Class index <-> COCO category id (`index1` for custom models, `coco91` for COCO-pretrained) |
| `layout.py` | Where every file lives (manifests, decoded frames, results); POSIX paths |
| `coco_io.py` | Loading ground truth / detections into pycocotools, quietly |
| `evaluation.py` | `Evaluation`: match once, read AP/AR per size bin (full-set result cached) |
| `ap_readout.py` | Reads AP / AR from COCOeval's precision and recall arrays |
| `resample.py` | Re-aggregates cached matches for a bootstrap draw or a per-video view |
| `curve.py` | `OperatingPoint` (one codec setting) and `curve()` (rates, accuracies) |
| `monotone.py` | Keeps the Pareto front of a curve before a BD-rate fit |
| `bdrate.py` | BD-rate, PCHIP (default) or cubic, plus `coverage()` of the shared range |
| `bootstrap.py` | Paired cluster bootstrap; `make_draws()` once, shared by all codecs and metrics; 95% interval (`ci95`) and the 98.3% Bonferroni one of week-2 q3 (`ci983`) |
| `fixed_points.py` | `bpp_at(target accuracy)` and `acc_at(target bpp)` on the cleaned curve, no extrapolation |
| `detect.py` | The single detector wrapper (fp32, seeded, deterministic kernels) |
| `gt_stats.py` | Health report of a ground truth: empty images, boxes per size bin |
| `provenance.py` | Git commit, package versions, file hashes, written next to every result |
| `runs.py` | Loads `results/<dataset>/<codec>/<setting>/` into OperatingPoints |

## Conventions

- Areas and boxes are in **original-image pixels**, even when a codec downscales.
- Bitrate is **bits per pixel of the original image**.
- `iscrowd=1` ground truth = an ignore region (VisDrone ignored areas, uncertain
  pseudo-labels, COCO crowd boxes): detections on it count neither for nor against.
- A "group" is the bootstrap's resampling unit: one image for COCO / VisDrone, a
  10-second video segment for the real frames (neighbouring frames are not independent).
- Every BD-rate is reported with the accuracy range it covers and each codec's best
  accuracy, because a codec that saturates early can show a "gain" it cannot cash in.
