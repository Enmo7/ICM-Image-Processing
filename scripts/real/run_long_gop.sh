#!/usr/bin/env bash
# Long-GOP study, rules/video_v2.yaml change1_long_gop: x265 + ROI d6-b6 (YOLO26s boxes
# at the encoder, updated every second) with a keyframe every 10 s vs every 1 s, same
# frames, same CRF grid as the 2026-11-02 predicted-ROI study. Run from the repo root
# only if step 0 (scripts/codecs/iframe_share.py) kept the arm.
#   bash scripts/real/run_long_gop.sh
# CPU: 6 workers x 4 x265 threads = 24 threads, so a real-time test can run beside it.
# GPU 0: the frozen detectors only, torch capped at 18% of the 8 GB (shared GPU). YOLO11m
# at 1280 px runs out of memory under that cap with batch 8 and 4, so it runs with batch
# 2 for BOTH arms. Batch size changes scores slightly (on the 1-s arm, ~70% of frames
# differ from the stored batch-8 run), so arms are only compared at the same batch.
# Output: results/real/long_gop_*.txt (curves, BD-rates, leave-one-clip-out).
set -eu
P=.venv/Scripts/python
R=results/real
C=data/real/chunks
COVERALL='F:\New Try Uniface\models\PPE\Coverall\coverall.pt'
PERSON='F:\New Try Uniface\yolo11m.pt'
ROI=x265v_crf_roi-yolo26s_640-d6-b6-tiny-small-medium
A1=$ROI-gop1s
A10=$ROI-gop10s

for g in 1 10; do
    $P scripts/codecs/x265_video.py --manifest data/real/manifest.json --results $R \
        --crfs 22 26 30 34 38 42 --chunks $C/manifest.json \
        --boxes $C/boxes_yolo26s_640.json --rois 6:6 --no-anchor \
        --gop-seconds $g --workers 6 --threads 4 > $R/long_gop_log_code_gop${g}s.txt 2>&1
done

$P scripts/gpu_capped.py 0.18 scripts/detect_all.py --weights "$COVERALL" \
    --gt data/real/gt_hardhat.json --tag hardhat --data data/real --results $R \
    --device 0 --only $A1 $A10
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
$P scripts/gpu_capped.py 0.18 scripts/detect_all.py --weights "$PERSON" \
    --gt data/real/gt_yolo11m_person.json --tag yolo11m_person --data data/real \
    --results $R --device 0 --only $A1 $A10 --batch 2

# Paired BD-rate, anchor = the 1-s GOP ROI codec; 2000 draws, seed 0, 10-s groups.
for t in "yolo11m_person gt_yolo11m_person" "hardhat gt_hardhat"; do
    set -- $t
    $P scripts/evaluate_curves.py --gt data/real/$2.json --results $R --tag $1 \
        --anchor $A1 --only $A10 --label long_gop --draws 2000 --seed 0 \
        > $R/long_gop_curves_$1.txt 2>&1
    $P scripts/real/loco_bd.py --gt data/real/$2.json --results $R --tag $1 \
        --anchor $A1 --test $A10 --metrics AP_all AP_tiny AP_small AP_medium AP_large \
        > $R/long_gop_loco_$1.txt 2>&1
done
echo long-gop-finished
