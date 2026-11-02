#!/usr/bin/env bash
# The learned codec's rate-accuracy curves: four qualities, with and without size weights.
#   bash scripts/train/run_curves.sh                  (from the repository root; GPU 0)
# lambda_t 0.2 and mse-scale 0.25 were chosen on val (results/coco/sweep_pool_yolo11m.txt).
# Each finished model is skipped on a rerun; one failed quality does not stop the others.
set -u
P=.venv/Scripts/python
W="F:/New Try Uniface/yolo11m.pt"

for gamma in 1.0 0.0; do
    tag=g${gamma/./}
    for q in 3 2 1 4; do
        run=curve_q${q}_$tag
        if [ ! -f runs/finetune/$run/finished ]; then
            $P scripts/train/finetune.py --quality $q --gamma $gamma --lambda-t 0.2 \
                --mse-scale 0.25 --weights "$W" --gt data/coco/gt_pool.json \
                --out runs/finetune/$run --steps 6000 --every 500 --batch 2 --crop 256 \
                && touch runs/finetune/$run/finished || { echo "FAILED training $run"; continue; }
        fi
        $P scripts/codecs/cheng2020.py --manifest data/coco/manifest_val500.json \
            --results results/coco --split test --qualities $q --workers 6 \
            --codec cheng2020_task_$tag --checkpoint runs/finetune/$run/best.pth \
            || echo "FAILED coding $run"
    done
done
echo curves-finished
