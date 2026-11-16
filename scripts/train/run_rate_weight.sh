#!/usr/bin/env bash
# Rate weight inside small boxes (rate_weight.py), decided on val only.
#   bash scripts/train/run_rate_weight.sh             (from the repository root; GPU 0)
#
# Two runs at q3, detection loss with gamma 0, settings of the second look, scored at the
# LAST step: rho = 0.5 and rho = 0.2 (bits in cells of tiny/small boxes cost half, or a
# fifth). Control: v2_q3_task_g00, the same run with rho = 1, already trained and coded.
#
# Decision rule, fixed before any of these runs. A rho goes to test curves only if BOTH:
#  (a) mechanism: bit density of tiny OR small boxes above the control's, with the 95%
#      bootstrap interval above zero (bits_table.py, pair v2_task_g00 -> the run, val);
#  (b) accuracy: its gain over the MSE val curve at equal bpp, averaged over AP_tiny and
#      AP_small (compare_points.py), beats the control's 0.0185 by at least 0.010.
# A point outside the MSE val curve (blank gain) fails (b). If both pass, the larger (b).
# Output: results/coco/rate_weight_yolo11m.txt and results/coco/bits_table_rate_weight_val.txt
set -u
P=.venv/Scripts/python
W="F:/New Try Uniface/yolo11m.pt"
CODE="scripts/codecs/cheng2020.py --manifest data/coco/manifest_val500.json \
      --results results/coco --split val --qualities 3 --workers 6"
COMMON="--quality 3 --gamma 0.0 --lambda-t 0.2 --mse-scale 0.25 --gt data/coco/gt_pool.json \
        --steps 6000 --every 500 --batch 2 --crop 256"

codecs="cheng2020_v2_q3_task_g00"
models=()
for rho in 0.5 0.2; do
    run=v3_q3_rw${rho/./}
    if [ ! -f runs/finetune/$run/last.pth ]; then
        $P scripts/train/finetune.py $COMMON --weights "$W" --rate-weight $rho \
            --out runs/finetune/$run || { echo "FAILED training $run"; continue; }
    fi
    $P $CODE --codec cheng2020_$run --checkpoint runs/finetune/$run/last.pth \
        || echo "FAILED coding $run"
    codecs="$codecs cheng2020_$run"
    models+=(--model $run=3:runs/finetune/$run/last.pth)
done

$P scripts/detect_all.py --weights "$W" --gt data/coco/gt_val500_val.json --tag yolo11m \
    --data data/coco --results results/coco --imgsz 640 --device 0 --only $codecs
$P scripts/train/compare_points.py --tag yolo11m --codecs $codecs --curve cheng2020_mse_val \
    | tee results/coco/rate_weight_yolo11m.txt
$P scripts/analysis/where_bits_go.py --split val "${models[@]}"
$P scripts/analysis/bits_table.py --split val --models mse_q3 v2_task_g00 v3_q3_rw05 v3_q3_rw02 \
    --pair v2_task_g00 v3_q3_rw05 --pair v2_task_g00 v3_q3_rw02 \
    | tee results/coco/bits_table_rate_weight_val.txt
echo rate-weight-finished
