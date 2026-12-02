#!/usr/bin/env bash
# Step 4a: curves, BD-rates, leave-one-video-out, subsets, recall after idle switches,
# then the decisions. Run from the repo root after encode_all.py, frames.py, labels.sh,
# judge.py and merge.py (see scripts/w2/README.md).
#   bash scripts/w2/run_eval.sh
# Same tools and convention as week 1 (scripts/real/run_long_gop.sh): evaluate_curves.py
# (paired cluster bootstrap over 10-s groups, 2000 draws, seed 0) and loco_bd.py. The
# independent studies run in parallel (CPU only; the machine has 80 logical cores).
set -eu
P=.venv/Scripts/python
R=results/w2
D=data/w2
HIK="hik_sos2 hik_sos1 hik_exit"
PUB="pub_bkk11 pub_bkk19 pub_dvo_market pub_dvo_barber pub_dvo_fbangoy pub_hermanus pub_reus"
curves() {  # tag anchor test label
    $P scripts/evaluate_curves.py --gt $D/gt_$1.json --results $R --tag $1 --anchor $2 \
        --only $3 --label $4 --draws 2000 --seed 0 > $R/$4_curves_$1.txt 2>&1
}
loco() {    # tag anchor test label metrics...
    local t=$1 an=$2 te=$3 l=$4; shift 4
    $P scripts/real/loco_bd.py --gt $D/gt_$t.json --results $R --tag $t --anchor $an \
        --test $te --metrics "$@" > $R/${l}_loco_$t.txt 2>&1
}
subset() {  # tag anchor test name out-label videos...
    local t=$1 an=$2 te=$3 n=$4 l=$5; shift 5
    $P scripts/w2/subset.py --gt $D/gt_$t.json --tag $t --anchor $an --test $te \
        --videos "$@" --metrics AP_all --out $R/${l}_subset_${n}_$t.json \
        > $R/${l}_subset_${n}_$t.txt 2>&1
}
# hardhat only if the judge ran (>= 30 helmet labels, judges.helmet_boxes)
HATS=$(ls $R/w2_roi/cq26/dets_hardhat.json 2>/dev/null && echo hardhat || true)
for t in yolo11m_person yolo26m_person yolo11m_vehicle ${HATS:+hardhat}; do
    curves $t w2_plain w2_roi q1 &
done
for t in yolo11m_person yolo26m_person; do curves $t w2_roi w2_roi_idle q2 & done
loco yolo11m_person w2_plain w2_roi q1 AP_all AP_small &
loco yolo26m_person w2_plain w2_roi q1 AP_all &
loco yolo11m_person w2_roi w2_roi_idle q2 AP_all &
subset yolo11m_person w2_plain w2_roi hik q1 $HIK &
subset yolo26m_person w2_plain w2_roi hik q1 $HIK &
subset yolo11m_person w2_plain w2_roi public q1 $PUB &
for s in "hik $HIK" "public $PUB"; do
    set -- $s; n=$1; shift
    subset yolo11m_vehicle w2_plain w2_roi $n q1 "$@" &
    subset yolo11m_vehicle w2_roi w2_roi_idle $n q2 "$@" &
done
wait
$P scripts/w2/recall_switch.py --tag yolo11m_person > $R/q2_recall_after_switch.txt 2>&1
$P scripts/w2/recall_switch.py --tag yolo26m_person >> $R/q2_recall_after_switch.txt 2>&1
$P scripts/w2/decide.py
$P scripts/w2/report.py
$P scripts/w2/plot.py
echo w2-eval-finished
