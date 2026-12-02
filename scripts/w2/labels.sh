#!/usr/bin/env bash
# Step 3b-0: pseudo-labels = each frozen judge on the SOURCE frames (week-1 tool and
# defaults: scripts/make_pseudo_gt.py, imgsz 1280, conf 0.05, score >= 0.5 label,
# 0.25-0.5 ignore). Run from the repo root after frames.py. GPU: one at a time: two
# fp32 judges at 1280 px (~3.2 GB each) next to the encoders overfilled the 8 GB card,
# Windows paged VRAM and both crawled (25 min, killed).
#   bash scripts/w2/labels.sh
# Copies of the labels and manifests (boxes and alias file names only, no pixels) go
# to results/w2/labels/ (tracked), so every number can be re-derived.
set -eu
P=.venv/Scripts/python
D=data/w2
Y11='F:/New Try Uniface/yolo11m.pt'
Y26=weights/yolo26m.pt
COVERALL='F:/New Try Uniface/models/PPE/Coverall/coverall.pt'
gt() {  # tag weights manifest classes...
    local t=$1 w=$2 m=$3; shift 3
    [ -f $D/gt_$t.json ] || $P scripts/make_pseudo_gt.py --weights "$w" \
        --manifest $D/$m --out $D/gt_$t.json --classes "$@" > $D/gt_$t.log.txt 2>&1
}
gt yolo11m_person "$Y11" manifest.json 0
gt yolo26m_person "$Y26" manifest.json 0
gt yolo11m_vehicle "$Y11" manifest.json 1 2 3 5 7
gt hardhat "$COVERALL" manifest_hik.json 1
mkdir -p results/w2/labels
cp $D/gt_*.json $D/manifest.json $D/manifest_hik.json results/w2/labels/
tail -n 3 $D/gt_*.log.txt
