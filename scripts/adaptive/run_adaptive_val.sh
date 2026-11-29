#!/usr/bin/env bash
# Detector-checked quality choice (select_quality.py), decided on val only.
#   bash scripts/adaptive/run_adaptive_val.sh          (from the repository root)
#
# Sources: the fine-tuned gamma 0 curve (curve_q1..q6_g00/best.pth, the checkpoints of
# the test curve) coded on the val split as cheng2020_task_g00_val, and the MSE codec on
# val (cheng2020_mse_val; q6 added here). Coding is CPU only (4 workers, so the GPU
# training running beside it is not starved of memory). Nothing is trained.
#
# Thresholds, fixed before any result: detector criteria tau in
# {0.5 0.6 0.7 0.8 0.85 0.9 0.95 1.0}; PSNR criterion tau in {24 26 ... 40} dB.
# The encoder's detector is YOLO11m (the frozen detector of the project).
#
# Decision rule, fixed before any of these runs. On val, YOLO11m, each criterion's
# curve against the fixed-level curve of the SAME codec (BD-rate, paired bootstrap):
#  (A1) a detector criterion ("all" or "small") goes to test only if its BD-rate on
#       AP_all is below -5% with the 95% interval below zero, for the gamma 0 codec;
#  (A2) if both pass, the one with the lower mean of its AP_all and AP_small BD-rates;
#  (A3) "psnr" is the ablation (adaptation without the detector) and never goes to test
#       as our method; it is reported beside the chosen criterion.
# YOLO26m (not used by the encoder) is scored too, as the check that the choice does not
# only please the detector it was made with.
# Output: results/coco/adaptive_val_<tag>_<source>.txt
set -u
P=.venv/Scripts/python
CODE="scripts/codecs/cheng2020.py --manifest data/coco/manifest_val500.json \
      --results results/coco --split val --workers 4"
SRC=cheng2020_task_g00_val
TAUS="0.5 0.6 0.7 0.8 0.85 0.9 0.95 1.0"
DB="24 26 28 30 32 34 36 38 40"

for q in 1 2 3 4 5 6; do
    $P $CODE --qualities $q --codec $SRC --checkpoint runs/finetune/curve_q${q}_g00/best.pth \
        || { echo "FAILED coding q$q"; exit 1; }
done
$P $CODE --qualities 6 --codec cheng2020_mse_val || { echo "FAILED coding mse q6"; exit 1; }

for pair in "yolo11m F:/New Try Uniface/yolo11m.pt" "yolo26m weights/yolo26m.pt"; do
    tag=${pair%% *}; w=${pair#* }
    $P scripts/detect_all.py --weights "$w" --gt data/coco/gt_val500_val.json --tag $tag \
        --data data/coco --results results/coco --imgsz 640 --device 0 \
        --only $SRC cheng2020_mse_val || { echo "FAILED detection $tag"; exit 1; }
done

for src in $SRC cheng2020_mse_val; do
    for c in all small; do
        $P scripts/adaptive/select_quality.py --codec $src --criterion $c --taus $TAUS
    done
    $P scripts/adaptive/select_quality.py --codec $src --criterion psnr --taus $DB
    for tag in yolo11m yolo26m; do
        $P scripts/evaluate_curves.py --gt data/coco/gt_val500.json --results results/coco \
            --tag $tag --anchor $src --split val --label adaptive \
            --only ${src}_adapt_all ${src}_adapt_small ${src}_adapt_psnr \
            > results/coco/adaptive_val_${tag}_${src}.txt 2>&1
    done
done
echo adaptive-val-finished
