#!/usr/bin/env bash
# Two more rate points for the fine-tuned codec (q5, q6), so its curve can reach 90% of
# the uncompressed AP. q1 to q4 stop at AP_all 0.50 (bpp@90% "never" in the M2 report).
#   bash scripts/train/run_high_rates.sh              (from the repository root; GPU 0)
#
# Gamma 0 only: it is the method. Gamma 1 was rejected twice (RESULTS 2026-11-03 and the
# val second look of 2026-11-15), so the test split is not spent on it again.
# Settings are exactly those of run_curves.sh (lambda_t 0.2, mse-scale 0.25, 6000 steps),
# chosen on val before any test run; nothing is tuned here. The checkpoint is best.pth,
# the same selection rule as q1 to q4 of this curve, so the curve has one rule
# throughout; last.pth is kept too.
# New summaries carry the label "highq", so the files cited in m2_progress.tex stay.
set -u
P=.venv/Scripts/python
W11="F:/New Try Uniface/yolo11m.pt"
W26=weights/yolo26m.pt
GT=data/coco/gt_val500.json

for q in 5 6; do
    run=curve_q${q}_g00
    if [ ! -f runs/finetune/$run/finished ]; then
        $P scripts/train/finetune.py --quality $q --gamma 0.0 --lambda-t 0.2 \
            --mse-scale 0.25 --weights "$W11" --gt data/coco/gt_pool.json \
            --out runs/finetune/$run --steps 6000 --every 500 --batch 2 --crop 256 \
            && touch runs/finetune/$run/finished || { echo "FAILED training $run"; continue; }
    fi
    $P scripts/codecs/cheng2020.py --manifest data/coco/manifest_val500.json \
        --results results/coco --split test --qualities $q --workers 6 \
        --codec cheng2020_task_g00 --checkpoint runs/finetune/$run/best.pth \
        || echo "FAILED coding $run"
done

# Both detectors on the new settings only (detect_all skips what is already done).
for pair in "yolo11m $W11" "yolo26m $W26"; do
    tag=${pair%% *}; w=${pair#* }
    $P scripts/detect_all.py --weights "$w" --gt data/coco/gt_val500_test.json --tag $tag \
        --data data/coco --results results/coco --imgsz 640 --device 0 \
        --only cheng2020_task_g00 || echo "FAILED detection $tag"
done

# BD-rates against the MSE codec and x265, then bpp@90% (CPU only).
for tag in yolo11m yolo26m; do
    for anchor in cheng2020_mse x265_crf; do
        $P scripts/evaluate_curves.py --gt $GT --results results/coco --tag $tag \
            --anchor $anchor --only cheng2020_task_g00 --split test --label highq \
            > results/coco/curves_${tag}_vs_${anchor}_test_highq.txt 2>&1
    done
    $P scripts/fixed_points.py \
        --summary results/coco/summary_${tag}_vs_cheng2020_mse_test_highq.json \
        > results/coco/fixed_points_${tag}_test_highq.txt
done
echo high-rates-finished
