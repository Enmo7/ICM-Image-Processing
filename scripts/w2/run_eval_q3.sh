#!/usr/bin/env bash
# q3 step 4: curves, BD-rates (95% and 98.3% intervals), leave-one-video-out, subsets,
# then the decision (rules/video_w2_q3.yaml). Run from the repo root after
# q3_encode.py, judge.py --codecs w2_q3A w2_q3B w2_q3C and q3_merge.py.
#   bash scripts/w2/run_eval_q3.sh
# Same tools and conventions as q1 (run_eval.sh): evaluate_curves.py (paired cluster
# bootstrap over 10-s groups, 2000 draws, seed 0; the draws depend only on the groups
# and the seed, so every part below resamples the very same frames), loco_bd.py,
# subset.py. One bootstrap of one arm and metric takes 1.5-2 h here, so each
# (judge, arm, metric) the rule needs is its own process, all in parallel (CPU only;
# 80 logical cores): primary judge AP_all + AP_small, other judge AP_all. RAM, not
# CPU, is the limit: each process holds ~1.4 GB on a 33 GB machine; the first run
# lost 6 parts and 1 subset to MemoryError (other jobs were running too), so every
# step skips what is already done and the script is simply run again.
# Parts: results/w2/q3_parts/; joined: results/w2/q3_curves_<tag>.txt.
set -eu
P=.venv/Scripts/python
R=results/w2
D=data/w2
Q=$R/q3_parts
mkdir -p $Q
HIK="hik_sos2 hik_sos1 hik_exit"
PUB="pub_bkk11 pub_bkk19 pub_dvo_market pub_dvo_barber pub_dvo_fbangoy pub_hermanus pub_reus"
part() {    # tag arm metric; skipped when its JSON exists (resumable)
    [ -f $Q/summary_$1_vs_w2_plain_q3$2_$3.json ] && return
    $P scripts/evaluate_curves.py --gt $D/gt_$1.json --results $R --tag $1 \
        --anchor w2_plain --only w2_q3$2 --label q3$2_$3 --metrics $3 --draws 2000 \
        --seed 0 > $Q/q3_curves_$1_$2_$3.txt 2>&1
    mv $R/summary_$1_vs_w2_plain_q3$2_$3.json $Q/
}
subset() {  # tag arm name videos...
    local t=$1 arm=$2 n=$3; shift 3
    [ -f $R/q3_subset_${n}_${t}_$arm.json ] && return
    $P scripts/w2/subset.py --gt $D/gt_$t.json --tag $t --anchor w2_plain \
        --test w2_q3$arm --videos "$@" --metrics AP_all \
        --out $R/q3_subset_${n}_${t}_$arm.json > $R/q3_subset_${n}_${t}_$arm.txt 2>&1
}
Y11=yolo11m_person
Y26=yolo26m_person
# arm: primary judge, other judge (rules arms: comments)
for spec in "A $Y11 $Y26" "B $Y26 $Y11" "C $Y11 $Y26"; do
    set -- $spec; arm=$1 pri=$2 oth=$3
    part $pri $arm AP_all &
    part $pri $arm AP_small &
    part $oth $arm AP_all &
    grep -q "AP_small: negative" $R/q3_loco_${pri}_$arm.txt 2>/dev/null ||
    $P scripts/real/loco_bd.py --gt $D/gt_$pri.json --results $R --tag $pri \
        --anchor w2_plain --test w2_q3$arm --metrics AP_all AP_small \
        > $R/q3_loco_${pri}_$arm.txt 2>&1 &
    subset $pri $arm hik $HIK &
    subset $pri $arm public $PUB &
done
wait
for t in $Y11 $Y26; do      # one table (rows de-duplicated) + every BD-rate line
    cat $Q/q3_curves_${t}_*.txt | grep -v '^BD-rate\|^->' | awk '!seen[$0]++' > $R/q3_curves_$t.txt
    grep -h '^BD-rate' $Q/q3_curves_${t}_*.txt >> $R/q3_curves_$t.txt
done
$P scripts/w2/decide_q3.py
echo q3-eval-finished
