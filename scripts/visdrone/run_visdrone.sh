#!/usr/bin/env bash
# VisDrone zero-shot stress test: every codec of the COCO study on 60 drone images.
#   bash scripts/visdrone/run_visdrone.sh classic      JPEG, x265, detector on originals
#   bash scripts/visdrone/run_visdrone.sh learned      cheng2020 MSE and fine-tuned g00
#   bash scripts/visdrone/run_visdrone.sh score [criterion]   adaptive choice + curves
# (from the repository root; subset built first by scripts/visdrone/subset.py --n 60)
#
# Nothing is trained or tuned here: detector, codecs, checkpoints (curve_q*_g00 best.pth,
# the test curve of COCO) and the adaptive criterion and thresholds all come from the
# COCO study. The criterion passed to "score" must be the one chosen on COCO val
# (scripts/adaptive/run_adaptive_val.sh); none = no adaptive curve.
# Detector size 1280 (icm/detect.py default): VisDrone frames are 960-1920 px wide and
# 640 would shrink their tiny objects below what any codec could be blamed for. The
# same size is used on the originals and on every decoded image.
# Output: results/visdrone/curves_<tag>_vs_<anchor>_test_visdrone.txt
set -u
P=.venv/Scripts/python
M=data/visdrone/manifest_val60.json
GT=data/visdrone/gt_val60.json
R=results/visdrone
W11="F:/New Try Uniface/yolo11m.pt"
W26=weights/yolo26m.pt
TAUS="0.5 0.6 0.7 0.8 0.85 0.9 0.95 1.0"

detect() {   # detect <codecs...>: both detectors on whatever is not detected yet
    for pair in "yolo11m $W11" "yolo26m $W26"; do
        tag=${pair%% *}; w=${pair#* }
        $P scripts/detect_all.py --weights "$w" --gt $GT --tag $tag --data data/visdrone \
            --results $R --imgsz 1280 --device 0 --only "$@" || echo "FAILED detection $tag"
    done
}

case "${1:-}" in
classic)
    $P scripts/codecs/jpeg.py --manifest $M --results $R --qualities 5 10 20 30 50 70 90
    $P scripts/codecs/x265.py --manifest $M --results $R --crfs 22 27 32 37 42 47
    detect jpeg x265_crf ;;
learned)
    $P scripts/codecs/cheng2020.py --manifest $M --results $R --workers 6 \
        --qualities 1 2 3 4 5 6 || exit 1
    for q in 1 2 3 4 5 6; do
        $P scripts/codecs/cheng2020.py --manifest $M --results $R --workers 6 \
            --qualities $q --codec cheng2020_task_g00 \
            --checkpoint runs/finetune/curve_q${q}_g00/best.pth || exit 1
    done
    detect cheng2020_mse cheng2020_task_g00 ;;
score)
    crit=${2:-none}
    only="cheng2020_mse cheng2020_task_g00 jpeg"
    if [ "$crit" != none ]; then
        $P scripts/adaptive/select_quality.py --results $R --gt $GT \
            --codec cheng2020_task_g00 --criterion $crit --taus $TAUS
        only="$only cheng2020_task_g00_adapt_$crit"
    fi
    for tag in yolo11m yolo26m; do
        for anchor in x265_crf cheng2020_mse cheng2020_task_g00; do
            $P scripts/evaluate_curves.py --gt $GT --results $R --tag $tag \
                --anchor $anchor --split test --label visdrone --only $only \
                > $R/curves_${tag}_vs_${anchor}_test_visdrone.txt 2>&1
        done
    done ;;
*)  echo "usage: $0 classic|learned|score [criterion]"; exit 2 ;;
esac
echo visdrone-$1-finished
