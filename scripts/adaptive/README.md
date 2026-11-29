# scripts/adaptive/ - detector-checked quality choice

The codec is unchanged; what changes is **which quality level each image gets**.

The encoder of a machine codec holds the original image and the frozen detector. So,
for each image, it can try the levels from the lowest up, decode, run the detector,
and stop at the first level where the detector still finds what it finds on the
original (agreement >= tau, `icm/agreement.py`). Easy images stop early and cost few
bits; images whose small objects vanish at low rate climb higher. The decoder is the
plain codec of the chosen level; the level travels in a one-byte header (counted).

No ground truth is used by the choice, and nothing is trained.

| File | What it does |
| --- | --- |
| `select_quality.py` | From a codec's per-level results, builds one new "codec" setting per tau (bpp, detections of every detector, chosen level per image) |
| `run_adaptive_val.sh` | Codes the val split at q1..q6, runs both detectors, builds the curves, scores them against the fixed-level curve; holds the decision rule |

Criteria: `all` (F1 of the two detector outputs), `small` (min of F1 and the recall of
small reference objects), `psnr` (lowest level reaching tau dB: adaptation without
the detector, the ablation).

Scored with `scripts/evaluate_curves.py`, anchor = the same codec at fixed levels,
so the BD-rate measures the choice alone. YOLO26m, which the encoder never sees, is
scored too.
