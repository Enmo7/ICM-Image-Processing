#!/usr/bin/env bash
# Plain arm through the Python pipe (edge.offline --multi) for the videos where the
# one-process shortcut (plain.py) was NOT byte-identical at CQ 38 (results/w2/checks.txt:
# pub_dvo_fbangoy, 29.97 fps; the three Hikvision AVIs). The difference was 1-6 bytes in
# every keyframe's parameter sets (decoded pictures identical, framemd5), i.e. header
# timing fields from the source timestamps; re-coding makes the anchor exact anyway.
#   bash scripts/w2/redo_plain.sh
set -eu
P=.venv/Scripts/python
for a in pub_dvo_fbangoy hik_sos2 hik_sos1 hik_exit; do
    src=$($P -c "import sys; sys.path.insert(0, 'scripts/w2'); from sources import source_path; print(source_path('$a'))")
    cut=$([[ $a == hik_* ]] && echo "--seconds 180" || true)
    $P -m edge.offline --file "$src" --out data/w2/enc/$a --boxes data/w2/enc/$a/boxes_yolo26s.json \
        --arm plain:cq26,cq30,cq34,cq42,cq46,cq50 --multi --log job_plain_pipe_multi.json $cut
done
