# icm/ - evaluation library

Everything needed to turn "detections on decoded images + bits per pixel" into
rate-accuracy curves, BD-rates and confidence intervals, per object size.

| File | Role |
| --- | --- |
| `sizes.py` | Size bins: tiny < 16², small 16²–32², coco_small < 32², medium, large |
| `coco_io.py` | Loading ground truth / detections into pycocotools, quietly |
| `evaluation.py` | `Evaluation`: match once, read AP/AR per size bin |
| `ap_readout.py` | Reads AP / AR from COCOeval's precision and recall arrays |
| `resample.py` | Re-aggregates cached matches for a bootstrap draw (no re-matching) |
| `curve.py` | `OperatingPoint` (one codec setting) and `curve()` (rates, accuracies) |
| `monotone.py` | Keeps the Pareto front of a curve before a BD-rate fit |
| `bdrate.py` | BD-rate, PCHIP (default) or cubic |
| `bootstrap.py` | Paired cluster bootstrap: 95% interval and P(gain) of a BD-rate |
| `detect.py` | The single detector wrapper used for pseudo-labels and evaluation |
| `runs.py` | Loads `results/<dataset>/<codec>/<setting>/` into OperatingPoints |

## Conventions

- Areas and boxes are in **original-image pixels**, even when a codec downscales.
- Bitrate is **bits per pixel of the original image**.
- `iscrowd=1` ground truth = an ignore region (VisDrone ignored areas, uncertain
  pseudo-labels): detections on it count neither for nor against a codec.
- A "group" is the bootstrap's resampling unit: one image for VisDrone, a 10-second
  video segment for the real frames (neighbouring frames are not independent).
