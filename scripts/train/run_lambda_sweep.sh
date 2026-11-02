#!/usr/bin/env bash
# Choose lambda_t on the val split: short runs at one quality, scored with the real coder.
#   bash scripts/train/run_lambda_sweep.sh            (from the repository root; GPU 0)
# The test split is never touched. Output: results/coco/sweep_lambda_t_yolo11m.txt
# Training and coding run one after the other, never together (memory, see cheng2020.py).
set -eu
P=.venv/Scripts/python
Q=3
W="F:/New Try Uniface/yolo11m.pt"
CODE="scripts/codecs/cheng2020.py --manifest data/coco/manifest_val500.json \
      --results results/coco --split val --qualities $Q --workers 6"
LAMBDAS="0.05 0.2 0.5"

$P $CODE --codec cheng2020_mse_val
codecs="cheng2020_mse_val"
for lt in $LAMBDAS; do
    run=sweep_q${Q}_g10_lt$lt
    $P scripts/train/finetune.py --quality $Q --gamma 1.0 --lambda-t $lt --weights "$W" \
        --out runs/finetune/$run --steps 1500 --every 250 --batch 2 --crop 256
    $P $CODE --codec cheng2020_$run --checkpoint runs/finetune/$run/best.pth
    codecs="$codecs cheng2020_$run"
done

$P scripts/filter_gt.py --gt data/coco/gt_val500.json --split val \
    --out data/coco/gt_val500_val.json
$P scripts/detect_all.py --weights "$W" --gt data/coco/gt_val500_val.json --tag yolo11m \
    --data data/coco --results results/coco --imgsz 640 --device 0
$P scripts/train/compare_points.py --tag yolo11m --split val --codecs $codecs \
    | tee results/coco/sweep_lambda_t_yolo11m.txt
echo sweep-finished
