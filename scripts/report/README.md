# scripts/report — figures for the milestone reports

Every figure in `m2_progress.tex` is made by one script here, from files the evaluation
already wrote. Nothing in this folder trains, codes or runs a detector.

| File | What it makes |
| --- | --- |
| `curve_figure.py` | Rate-accuracy curves (AP_all, AP_tiny, AP_small against bpp) from a `summary_*.json` of `scripts/evaluate_curves.py`. |
| `qualitative.py` | Crops of the same small objects through x265, the MSE codec and the fine-tuned codec at about the same rate, found boxes in green, missed in red. |
| `boxes.py` | Helpers for `qualitative.py`: which ground-truth boxes are tiny/small, and which of them a detection found (IoU >= 0.5, same class). Tested in `tests/test_report_boxes.py`. |

Reproduce the M2 figures (CPU only: the evaluation takes about an hour per detector,
the figures a minute):

```bash
python scripts/evaluate_curves.py --gt data/coco/gt_val500.json --results results/coco \
    --tag yolo11m --anchor jpeg --only x265_crf cheng2020_mse cheng2020_task_g00 \
    cheng2020_task_g10 --split test --label m2
python scripts/report/curve_figure.py --summary results/coco/summary_yolo11m_test_m2.json \
    results/coco/summary_yolo11m_vs_cheng2020_mse_test_highq.json   # adds q5, q6
python scripts/report/qualitative.py --tag yolo11m
```

Rules the figures follow:
- **The qualitative images are not hand-picked.** They are the test images with the most
  tiny + small boxes, a rule fixed before looking. The figure can show a loss as easily
  as a gain, and the report caption says what it actually shows.
- **Only COCO images**, never the site-video frames (they show employees).
- `figures/m2_qualitative.png` holds COCO image content under Flickr licences, so it is
  gitignored; the curve figure holds only numbers and is committed.
