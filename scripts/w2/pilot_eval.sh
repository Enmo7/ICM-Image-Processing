#!/usr/bin/env bash
# Pilot (rules/pilot_v1.yaml), steps after pilot_encode.py, for ONE split:
#   bash scripts/w2/pilot_eval.sh dev            # the whole CQ grid
#   PILOT_CQS=38,40,42 bash scripts/w2/pilot_eval.sh test
#   PILOT_CQS=38,40,42 bash scripts/w2/pilot_eval.sh v2   # rules/pilot_v2.yaml: data/pilot2/,
#                  results/pilot2/test/; labels made per segment (pilot2_labels.py)
# All on the week-2 tools with W2_SET=pilot (sources.py: data/pilot/<split>/,
# results/pilot/<split>/, 1-min groups):
#   frames.py      sampled source frames (1 per s, as the encoder received them) + manifest
#   labels         week 1's make_pseudo_gt.py, YOLO11m and YOLO26m persons (imgsz 1280,
#                  score >= 0.5 label, 0.25-0.5 ignore); no hardhat, no vehicles
#   PNG frames     deleted once both label files exist (1080p PNGs are ~3 MB each and F:
#                  is nearly full; frames.py re-creates them, byte-identical decode)
#   judge.py       both judges on every CQ of the split
#   q3_merge.py    results layout (bpp.json, dets_<tag>.json, q3_rates.json)
#   pilot_camera.py, pilot_ratio.py   camera payload, bytes ratio per CQ
#   pilot_ap.py    AP_all / AP_small per (judge, CQ), one process each, in parallel
set -eu
export W2_SET=pilot PILOT_SPLIT=$1
P=.venv/Scripts/python
S="import sys; sys.path.insert(0, 'scripts/w2'); import sources as s"
D=$($P -c "$S; print(s.DATA.relative_to(s.ROOT).as_posix())")
R=$($P -c "$S; print(s.RESULTS.relative_to(s.ROOT).as_posix())")
mkdir -p $R/labels
if [ "$1" = v2 ]; then          # 24 videos: PNGs and labels one segment at a time
    [ -f $D/gt_yolo26m_person.json ] || $P scripts/w2/pilot2_labels.py > $D/labels.txt 2>&1
fi
# labels made already (e.g. while the last encodes ran): the PNGs are gone, skip frames
[ -f $D/gt_yolo26m_person.json ] || $P scripts/w2/frames.py > $D/frames.txt 2>&1
for spec in "yolo11m_person:F:/New Try Uniface/yolo11m.pt" "yolo26m_person:weights/yolo26m.pt"; do
    t=${spec%%:*} w=${spec#*:}
    [ -f $D/gt_$t.json ] || $P scripts/make_pseudo_gt.py --weights "$w" \
        --manifest $D/manifest.json --out $D/gt_$t.json --classes 0 > $D/gt_$t.log.txt 2>&1
done
cp $D/gt_*_person.json $D/manifest.json $R/labels/
rm -rf $D/frames
ALIASES=$($P -c "import sys; sys.path.insert(0, 'scripts/w2'); import sources; print(*sources.ALIASES)")
CQS=$($P -c "import sys; sys.path.insert(0, 'scripts/w2'); import sources; print(*sources.ARMS['w2_plain'][1])")
$P scripts/w2/judge.py --aliases $ALIASES --codecs w2_plain > $D/judge.txt 2>&1
$P scripts/w2/q3_merge.py --codecs w2_plain > $D/merge.txt 2>&1
$P scripts/w2/pilot_camera.py > $D/camera.txt 2>&1
$P scripts/w2/pilot_ratio.py > $R/ratio.txt 2>&1
for t in yolo11m_person yolo26m_person; do
    for q in $CQS; do
        $P scripts/w2/pilot_ap.py --tag $t --cq $q > $D/ap_${t}_cq$q.txt 2>&1 &
    done
done
wait
echo pilot-eval-$1-finished
