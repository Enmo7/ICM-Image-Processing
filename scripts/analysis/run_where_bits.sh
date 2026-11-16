#!/usr/bin/env bash
# Where the bits go, for every learned-codec model of the project, on val and on test.
#   bash scripts/analysis/run_where_bits.sh          (from the repository root; GPU 0)
#
# Two questions (RESULTS.md 2026-11-16):
#  1. Does the size weight move bits towards small objects? gamma 1 against gamma 0 at
#     the same level: the curve models (best.pth) and the second-look models (q3,
#     last.pth, the fairer pair), detection loss and feature loss.
#  2. Where do the extra bits of the high levels go? gamma 0 from q4 to q6, against the
#     MSE codec over the same step.
# Only measures (no training, no choice of anything), so the test split is used as well:
# the high-rate finding was made there.
set -u
P=.venv/Scripts/python
F=runs/finetune
args=()
for q in 1 2 3 4 5 6; do
    args+=(--model mse_q$q=$q --model g00_q$q=$q:$F/curve_q${q}_g00/best.pth)
done
for q in 1 2 3 4; do
    args+=(--model g10_q$q=$q:$F/curve_q${q}_g10/best.pth)
done
for v in task_g00 task_g10 feat_g00 feat_g10; do
    args+=(--model v2_$v=3:$F/v2_q3_$v/last.pth)
done

for split in val test; do
    $P scripts/analysis/where_bits_go.py --split $split "${args[@]}" || echo "FAILED $split"
done
echo where-bits-finished
