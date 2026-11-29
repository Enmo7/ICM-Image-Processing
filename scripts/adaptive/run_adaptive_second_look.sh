#!/usr/bin/env bash
# Second look at the detector-checked choice, on val only, after run_adaptive_val.sh failed
# its rule (A1): "all" +56.8% and "small" +70.1% BD-rate on AP_all, i.e. MORE bits.
#   bash scripts/adaptive/run_adaptive_second_look.sh
#
# Diagnosis from the val log, not from accuracy: at tau >= 0.9 about half the images
# pass at no level (the detector is never fully stable) and fall back to q6, the most
# expensive level, for no agreement gained. The one change: --fallback best (such an
# image gets the level where agreement was highest, lowest level on ties). Thresholds,
# criteria, detector and data are those of the first run. No other variant is tried.
#
# Decision rule, fixed before this run: the same as (A1)/(A2) of run_adaptive_val.sh,
# on the gamma 0 codec, YOLO11m. If neither criterion passes, the method is reported as
# a negative result and does not go to test (the VisDrone run then scores no adaptive
# curve either).
# Output: results/coco/adaptive_second_look_<tag>.txt
set -u
P=.venv/Scripts/python
SRC=cheng2020_task_g00_val
TAUS="0.5 0.6 0.7 0.8 0.85 0.9 0.95 1.0"
for c in all small; do
    $P scripts/adaptive/select_quality.py --codec $SRC --criterion $c --taus $TAUS \
        --fallback best --out ${SRC}_adapt2_$c
done
for tag in yolo11m yolo26m; do
    $P scripts/evaluate_curves.py --gt data/coco/gt_val500.json --results results/coco \
        --tag $tag --anchor $SRC --split val --label adaptive2 \
        --only ${SRC}_adapt2_all ${SRC}_adapt2_small \
        > results/coco/adaptive_second_look_${tag}.txt 2>&1
done
echo adaptive-second-look-finished
