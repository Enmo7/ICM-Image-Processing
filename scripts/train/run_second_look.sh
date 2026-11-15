#!/usr/bin/env bash
# Second look at the size weight, decided on val only (the test split was used once).
#   bash scripts/train/run_second_look.sh             (from the repository root; GPU 0)
#
# Four runs at q3, all scored at the LAST step (last.pth), so no pair differs in where it
# was picked:
#   task_g00 / task_g10   detection loss, gamma 0 / 1  (the first study, re-run fairly)
#   feat_g00 / feat_g10   feature distance, gamma 0 / 1 (the M1 fallback; no detection loss)
# lambda_f = 80 by a rule fixed before any run: lambda_f * F = lambda_t * task on the MSE
# q3 model (0.0122 * 80 = 0.98, against 0.2 * 5.13 = 1.03).
#
# Decision rule, fixed before the results: a weighted form goes to test curves only if
# its gain over the MSE curve at equal bpp, averaged over AP_tiny and AP_small, beats
# that of its own gamma = 0 control. Output: results/coco/second_look_yolo11m.txt
set -u
P=.venv/Scripts/python
W="F:/New Try Uniface/yolo11m.pt"
CODE="scripts/codecs/cheng2020.py --manifest data/coco/manifest_val500.json \
      --results results/coco --split val --qualities 3 --workers 6"
COMMON="--quality 3 --mse-scale 0.25 --gt data/coco/gt_pool.json \
        --steps 6000 --every 500 --batch 2 --crop 256"

codecs=""
for spec in "task_g00 0.0 0.2 0" "task_g10 1.0 0.2 0" "feat_g00 0.0 0 80" "feat_g10 1.0 0 80"; do
    set -- $spec
    run=v2_q3_$1
    if [ ! -f runs/finetune/$run/last.pth ]; then
        $P scripts/train/finetune.py $COMMON --weights "$W" --gamma $2 --lambda-t $3 --lambda-f $4 \
            --out runs/finetune/$run || { echo "FAILED training $run"; continue; }
    fi
    $P $CODE --codec cheng2020_$run --checkpoint runs/finetune/$run/last.pth \
        || echo "FAILED coding $run"
    codecs="$codecs cheng2020_$run"
done

$P scripts/detect_all.py --weights "$W" --gt data/coco/gt_val500_val.json --tag yolo11m \
    --data data/coco --results results/coco --imgsz 640 --device 0 --only $codecs
$P scripts/train/compare_points.py --tag yolo11m --codecs $codecs --curve cheng2020_mse_val \
    | tee results/coco/second_look_yolo11m.txt
echo second-look-finished
