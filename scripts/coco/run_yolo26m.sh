#!/usr/bin/env bash
# COCO val500 with YOLO26m as the frozen detector: no re-encoding, same decoded images.
#   bash scripts/coco/run_yolo26m.sh           (from the repository root; GPU 0)
# Three studies against x265_crf, the same as for YOLO11m: all images, the test split,
# and the images holding a tiny or small object. Output: results/coco/curves_yolo26m_*.
set -u
P=.venv/Scripts/python
R=results/coco
ROI="x265_crf_roi-val500-d6-b0-tiny-small x265_crf_roi-val500-d6-b6-tiny-small x265_crf_roi-val500-d10-b10-tiny-small"

$P scripts/detect_all.py --weights weights/yolo26m.pt --gt data/coco/gt_val500.json \
    --tag yolo26m --data data/coco --results $R --imgsz 640 --device 0

common="--results $R --tag yolo26m --anchor x265_crf --only $ROI"
$P scripts/evaluate_curves.py --gt data/coco/gt_val500.json $common \
    > $R/curves_yolo26m_vs_x265_crf.txt 2>&1
$P scripts/evaluate_curves.py --gt data/coco/gt_val500.json $common --split test \
    > $R/curves_yolo26m_vs_x265_crf_test.txt 2>&1
$P scripts/evaluate_curves.py --gt data/coco/gt_val500_with_tiny_small.json $common \
    --label targetframes > $R/curves_yolo26m_vs_x265_crf_targetframes.txt 2>&1
echo yolo26m-finished
