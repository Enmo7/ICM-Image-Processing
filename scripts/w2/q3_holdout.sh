#!/usr/bin/env bash
# q3 holdout (rules/video_w2_q3.yaml report_only): arm A vs plain on the 3 live camera
# recordings, same judges and method, POINT ESTIMATE only (not a gate). Run from the
# repo root after q3_holdout_src.py, q3_encode.py --arms w2_q3A and q3_holdout_plain.py
# (all with W2_SET=holdout).
#   bash scripts/w2/q3_holdout.sh
# Steps, all on the q1 tools with W2_SET=holdout (sources.py: data/w2h/, results/w2/holdout/):
#   frames.py   sampled source frames (1 per s, as the encoder received them) + manifest
#   labels      week 1's make_pseudo_gt.py, YOLO11m and YOLO26m persons (imgsz 1280,
#               score >= 0.5 label, 0.25-0.5 ignore); no hardhat, no vehicles
#   judge.py    both judges on plain CQ 26-50 and arm A CQ 26-42
#   q3_merge.py results layout (bpp.json, dets_<tag>.json, q3_rates.json)
#   curves      evaluate_curves.py with --draws 0: the BD-rate point, no interval
#   loco        loco_bd.py over the 3 cameras (context only)
set -eu
export W2_SET=holdout
P=.venv/Scripts/python
D=data/w2h
R=results/w2/holdout
mkdir -p $R/labels
$P scripts/w2/frames.py > $D/frames.txt 2>&1
for spec in "yolo11m_person:F:/New Try Uniface/yolo11m.pt" "yolo26m_person:weights/yolo26m.pt"; do
    t=${spec%%:*} w=${spec#*:}
    [ -f $D/gt_$t.json ] || $P scripts/make_pseudo_gt.py --weights "$w" \
        --manifest $D/manifest.json --out $D/gt_$t.json --classes 0 > $D/gt_$t.log.txt 2>&1
done
cp $D/gt_*_person.json $D/manifest.json $R/labels/
$P scripts/w2/judge.py --aliases cam102 cam402 cam502 --codecs w2_plain w2_q3A \
    > $D/judge.txt 2>&1
$P scripts/w2/q3_merge.py --codecs w2_plain w2_q3A > $D/merge.txt 2>&1
for t in yolo11m_person yolo26m_person; do
    $P scripts/evaluate_curves.py --gt $D/gt_$t.json --results $R --tag $t \
        --anchor w2_plain --only w2_q3A --label q3holdout --metrics AP_all AP_small \
        --draws 0 > $R/q3_holdout_curves_$t.txt 2>&1
    $P scripts/real/loco_bd.py --gt $D/gt_$t.json --results $R --tag $t --anchor w2_plain \
        --test w2_q3A --metrics AP_all > $R/q3_holdout_loco_$t.txt 2>&1
done
echo q3-holdout-finished
