#!/usr/bin/env bash
# Pilot of the Iino et al. (ICIP 2024) reproduction: one run at q3, scored on val.
#   bash scripts/train/run_iino_pilot.sh              (from the repository root; GPU 0)
#
# Iino is the PRIOR method, a baseline: its settings come from the paper (alpha 0.5) or
# are the ones every run of ours uses (lambda_t 0.2, mse-scale 0.25, 6000 steps, last.pth),
# and nothing here is tuned on its AP. The pilot only checks that the reproduction
# trains: the branch's loss falls during the warm-up and the joint steps, the detector
# stays frozen (finetune.py stops otherwise), and rate and AP are in the range of the
# control v2_q3_task_g00 (the same run without the branch). The full curve q1-q6 on the
# test split comes after, as for the fine-tuned codec.
# Output: results/coco/iino_pilot_yolo11m.txt, results/coco/bits_table_iino_val.txt
set -u
P=.venv/Scripts/python
W="F:/New Try Uniface/yolo11m.pt"
run=v4_q3_iino

if [ ! -f runs/finetune/$run/last.pth ]; then
    $P scripts/train/finetune.py --quality 3 --gamma 0.0 --lambda-t 0.2 --mse-scale 0.25 \
        --gt data/coco/gt_pool.json --steps 6000 --every 500 --batch 2 --crop 256 \
        --weights "$W" --aux-alpha 0.5 --aux-lr 1e-4 --aux-warmup 4000 \
        --out runs/finetune/$run || { echo "FAILED training $run"; exit 1; }
fi
$P scripts/codecs/cheng2020.py --manifest data/coco/manifest_val500.json --results results/coco \
    --split val --qualities 3 --workers 6 --codec cheng2020_$run \
    --checkpoint runs/finetune/$run/last.pth || echo "FAILED coding $run"
$P scripts/detect_all.py --weights "$W" --gt data/coco/gt_val500_val.json --tag yolo11m \
    --data data/coco --results results/coco --imgsz 640 --device 0 \
    --only cheng2020_v2_q3_task_g00 cheng2020_$run
$P scripts/train/compare_points.py --tag yolo11m --curve cheng2020_mse_val \
    --codecs cheng2020_v2_q3_task_g00 cheng2020_$run | tee results/coco/iino_pilot_yolo11m.txt
$P scripts/analysis/where_bits_go.py --split val --model $run=3:runs/finetune/$run/last.pth
$P scripts/analysis/bits_table.py --split val --models mse_q3 v2_task_g00 $run \
    --pair v2_task_g00 $run | tee results/coco/bits_table_iino_val.txt
echo iino-pilot-finished
