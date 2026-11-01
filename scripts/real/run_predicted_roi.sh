#!/usr/bin/env bash
# Predicted-ROI study on the site videos: the light detector at the encoder, the frozen
# detectors after decoding. Run from the repository root.
#   bash scripts/real/run_predicted_roi.sh           (GPU 0: detectors and MS-SSIM)
# x265 itself has no GPU path; a hardware encoder would be a different codec from every
# anchor in RESULTS.md. Output: results/real/curves_*_predicted*.txt and their summaries.
set -u
P=.venv/Scripts/python
R=results/real
C=data/real/chunks
COVERALL='F:\New Try Uniface\models\PPE\Coverall\coverall.pt'
PERSON='F:\New Try Uniface\yolo11m.pt'
VIDEO_ROI="x265v_crf_roi-yolo26s_640-d6-b0-tiny-small-medium x265v_crf_roi-yolo26s_640-d6-b6-tiny-small-medium"
FRAME_ROI="x265_crf_roi-boxes_yolo11s_640-d6-b0-tiny-small-medium x265_crf_roi-boxes_yolo11s_640-d6-b6-tiny-small-medium x265_crf_roi-boxes_yolo11s_640-d10-b10-tiny-small-medium"

$P scripts/codecs/x265_video.py --manifest data/real/manifest.json --results $R \
    --crfs 22 26 30 34 38 42 --chunks $C/manifest.json \
    --boxes $C/boxes_yolo26s_640.json --rois 6:0 6:6

$P scripts/detect_all.py --weights "$COVERALL" --gt data/real/gt_hardhat.json \
    --tag hardhat --data data/real --results $R --device 0
$P scripts/detect_all.py --weights "$PERSON" --gt data/real/gt_yolo11m_person.json \
    --tag yolo11m_person --data data/real --results $R --device 0

for t in "hardhat gt_hardhat" "yolo11m_person gt_yolo11m_person"; do
    set -- $t
    $P scripts/evaluate_curves.py --gt data/real/$2.json --results $R --tag $1 \
        --anchor x265v_crf --only $VIDEO_ROI --label predicted \
        > $R/curves_$1_vs_x265v_crf_predicted.txt 2>&1
    $P scripts/evaluate_curves.py --gt data/real/$2.json --results $R --tag $1 \
        --anchor x265_crf --only $FRAME_ROI --label predicted \
        > $R/curves_$1_vs_x265_crf_predicted.txt 2>&1
done
echo study-finished
