#!/usr/bin/env bash
# Full curve of the Iino et al. (ICIP 2024) reproduction, q1-q6, scored on the test split.
#   bash scripts/train/run_iino_curve.sh              (from the repository root; GPU 0)
#
# Iino is the prior method, a baseline: settings from the paper (alpha 0.5) or shared
# with every run of ours (lambda_t 0.2, mse-scale 0.25, gamma 0, 6000 steps); the branch
# warm-up (4000 steps, lr 1e-4) was fixed before the pilot and is not tuned. Checkpoint:
# best.pth, the selection rule of the fine-tuned gamma 0 curve it is compared with, so
# both curves follow one rule. q3 is the val pilot (run_iino_pilot.sh), same settings.
# Compared with: the MSE codec, x265, and our fine-tuned gamma 0 curve (the run without
# the branch), both detectors; then bpp@90% and the bit measurement on test.
# GPU cap 0.35, not 0.25: at q4-q6 the latent is wider (192 channels) and the branch
# no longer fits in 2 GB. The cap is memory only; it changes no result. If any training
# fails, the script stops before evaluation, so no partial curve is ever scored.
set -u
P=.venv/Scripts/python
W11="F:/New Try Uniface/yolo11m.pt"
W26=weights/yolo26m.pt
GT=data/coco/gt_val500.json
C=cheng2020_iino
failed=0

[ -d runs/finetune/curve_q3_iino ] || cp -r runs/finetune/v4_q3_iino runs/finetune/curve_q3_iino
models=()
for q in 1 2 3 4 5 6; do
    run=curve_q${q}_iino
    if [ ! -f runs/finetune/$run/last.pth ]; then
        $P scripts/train/finetune.py --quality $q --gamma 0.0 --lambda-t 0.2 --mse-scale 0.25 \
            --gt data/coco/gt_pool.json --steps 6000 --every 500 --batch 2 --crop 256 \
            --weights "$W11" --aux-alpha 0.5 --aux-lr 1e-4 --aux-warmup 4000 \
            --gpu-share 0.35 --out runs/finetune/$run \
            || { echo "FAILED training $run"; failed=1; continue; }
    fi
    $P scripts/codecs/cheng2020.py --manifest data/coco/manifest_val500.json \
        --results results/coco --split test --qualities $q --workers 6 \
        --codec $C --checkpoint runs/finetune/$run/best.pth || echo "FAILED coding $run"
    models+=(--model iino_q$q=$q:runs/finetune/$run/best.pth)
done
[ $failed = 0 ] || { echo "training failed: not scoring a partial curve"; exit 1; }

for pair in "yolo11m $W11" "yolo26m $W26"; do
    tag=${pair%% *}; w=${pair#* }
    $P scripts/detect_all.py --weights "$w" --gt data/coco/gt_val500_test.json --tag $tag \
        --data data/coco --results results/coco --imgsz 640 --device 0 --only $C \
        || echo "FAILED detection $tag"
done
$P scripts/analysis/where_bits_go.py --split test "${models[@]}" || echo "FAILED bits"

for tag in yolo11m yolo26m; do
    for anchor in cheng2020_task_g00 cheng2020_mse x265_crf; do
        $P scripts/evaluate_curves.py --gt $GT --results results/coco --tag $tag \
            --anchor $anchor --only $C --split test --label iino \
            > results/coco/curves_${tag}_vs_${anchor}_test_iino.txt 2>&1
    done
    $P scripts/fixed_points.py \
        --summary results/coco/summary_${tag}_vs_cheng2020_task_g00_test_iino.json \
        > results/coco/fixed_points_${tag}_test_iino.txt
done
echo iino-curve-finished
