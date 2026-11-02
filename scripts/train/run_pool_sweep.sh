#!/usr/bin/env bash
# Second tuning round, after the first overfitted on 300 images: the larger training pool,
# with the pixel term kept or reduced. Scored with the real coder on val, against MSE q1-q3.
#   bash scripts/train/run_pool_sweep.sh              (from the repository root; GPU 0)
# The test split is never touched. Output: results/coco/sweep_pool_yolo11m.txt
set -eu
P=.venv/Scripts/python
Q=3
W="F:/New Try Uniface/yolo11m.pt"
CODE="scripts/codecs/cheng2020.py --manifest data/coco/manifest_val500.json \
      --results results/coco --split val --workers 6"

$P scripts/coco/train_pool.py --out data/coco/gt_pool.json
$P $CODE --qualities 1 2 --codec cheng2020_mse_val
codecs="cheng2020_mse_val"
checkpoints=""
for scale in 1.0 0.25; do
    run=pool_q${Q}_g10_lt0.2_m$scale
    $P scripts/train/finetune.py --quality $Q --gamma 1.0 --lambda-t 0.2 --mse-scale $scale \
        --weights "$W" --gt data/coco/gt_pool.json --out runs/finetune/$run \
        --steps 3000 --every 250 --batch 2 --crop 256
    $P $CODE --qualities $Q --codec cheng2020_$run --checkpoint runs/finetune/$run/best.pth
    codecs="$codecs cheng2020_$run"
    checkpoints="$checkpoints runs/finetune/$run/best.pth"
done

$P scripts/detect_all.py --weights "$W" --gt data/coco/gt_val500_val.json --tag yolo11m \
    --data data/coco --results results/coco --imgsz 640 --device 0
$P scripts/train/compare_points.py --tag yolo11m --split val --codecs $codecs \
    | tee results/coco/sweep_pool_yolo11m.txt
$P scripts/train/task_floor.py --quality $Q --gamma 1 --weights "$W" --checkpoint $checkpoints \
    | tee -a results/coco/sweep_pool_yolo11m.txt
echo sweep-finished
