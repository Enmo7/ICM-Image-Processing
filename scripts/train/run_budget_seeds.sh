#!/usr/bin/env bash
# Budget check and seed noise, at q3, decided on val only (the test split is not used).
#   bash scripts/train/run_budget_seeds.sh            (from the repository root; GPU 0)
#
# Two questions left open in M2:
#  1. Budget: do plain fine-tuning and the Iino et al. branch change with 3x the steps
#     (18000 instead of 6000)? Runs v5_q3_g00_18k and v5_q3_iino_18k; same settings as
#     v2_q3_task_g00 and v4_q3_iino otherwise (the Iino branch warm-up stays 4000 steps).
#  2. Seed noise: how much does the val score move when only the training seed changes?
#     Runs v5_q3_g00_s1 and v5_q3_g00_s2 = v2_q3_task_g00 with --seed 1 and 2.
# All scored at the LAST step (last.pth), like the second look.
#
# Score of a run: its gain over the MSE val curve at equal bpp (compare_points.py),
# averaged over AP_tiny and AP_small; AP_all gain reported beside it.
# Seed SD = sample SD of the score over seeds 0, 1, 2 (v2_q3_task_g00, s1, s2).
#
# Decision rules, fixed before any of these runs:
#  (B1) "More budget helps plain fine-tuning" only if score(g00_18k) - score(g00 seed 0)
#       > max(0.010, 2 x seed SD).
#  (B2) "Our Iino gap is a budget artefact" only if score(iino_18k) - score(g00_18k)
#       > max(0.010, 2 x seed SD). Otherwise the M2 conclusion (no gain from the branch
#       in our setting) stands at 3x the budget.
#  (S)  Any earlier val decision whose margin was smaller than 2 x seed SD is reported
#       as within seed noise in the final report.
# Output: results/coco/budget_seeds_yolo11m.txt
set -u
P=.venv/Scripts/python
W="F:/New Try Uniface/yolo11m.pt"
CODE="scripts/codecs/cheng2020.py --manifest data/coco/manifest_val500.json \
      --results results/coco --split val --qualities 3 --workers 6"
COMMON="--quality 3 --gamma 0.0 --lambda-t 0.2 --mse-scale 0.25 --gt data/coco/gt_pool.json \
        --every 500 --batch 2 --crop 256"
IINO="--aux-alpha 0.5 --aux-lr 1e-4 --aux-warmup 4000"

train() {   # train <run> <extra args...>; skipped when last.pth already exists
    run=$1; shift
    [ -f runs/finetune/$run/last.pth ] && return 0
    $P scripts/train/finetune.py $COMMON --weights "$W" "$@" --out runs/finetune/$run
}

codecs="cheng2020_v2_q3_task_g00 cheng2020_v4_q3_iino"
for spec in "v5_q3_g00_s1 --steps 6000 --seed 1" "v5_q3_g00_s2 --steps 6000 --seed 2" \
            "v5_q3_g00_18k --steps 18000" "v5_q3_iino_18k --steps 18000 $IINO"; do
    set -- $spec
    run=$1; shift
    train $run "$@" || { echo "FAILED training $run"; continue; }
    $P $CODE --codec cheng2020_$run --checkpoint runs/finetune/$run/last.pth \
        || echo "FAILED coding $run"
    codecs="$codecs cheng2020_$run"
done

$P scripts/detect_all.py --weights "$W" --gt data/coco/gt_val500_val.json --tag yolo11m \
    --data data/coco --results results/coco --imgsz 640 --device 0 --only $codecs
$P scripts/train/compare_points.py --tag yolo11m --codecs $codecs --curve cheng2020_mse_val \
    | tee results/coco/budget_seeds_yolo11m.txt
echo budget-seeds-finished
