#!/usr/bin/env bash
# One timing run of rules/video_w2.yaml realtime_e1_week2 with a card log beside it.
#
#   bash scripts/w2/e1_timing.sh NAME -- <edge.multi_cli args without --name>
#   bash scripts/w2/e1_timing.sh k4_1080_plain -- --no-roi --alias pub_bkk11 pub_bkk19 \
#        pub_dvo_market pub_hermanus --loop --offset-s 17 --seconds 120
#
# Why a wrapper: the run.json of edge.multi_cli holds OUR processes (Windows per-process
# GPU counter) and a card total every 2 s, but not what else used the card. The GPU is
# shared with the user's Uniface program (and anything else running), so this script
# also keeps nvidia-smi's own samples every 5 s (memory, GPU / encoder / decoder load,
# NVENC sessions) and the list of compute processes at the start (names only, no pid
# arguments are stored) in data/camera/out/NAME/ (git-ignored, like every output).
# Runs are sequential on purpose: two timing runs at once would measure each other.
set -euo pipefail
cd "$(dirname "$0")/../.."
NAME="$1"; shift
[ "${1:-}" = "--" ] && shift
OUT="data/camera/out/$NAME"
mkdir -p "$OUT"
# What else holds the card before we start (process names only; WDDM shows no memory).
nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader \
  > "$OUT/compute_apps_start.csv" 2>/dev/null || true
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,utilization.encoder,utilization.decoder,encoder.stats.sessionCount \
  --format=csv,noheader,nounits -l 5 > "$OUT/nvsmi.csv" 2>/dev/null &
LOGGER=$!
trap 'kill $LOGGER 2>/dev/null || true' EXIT
.venv/Scripts/python -m edge.multi_cli --name "$NAME" "$@" 2>&1 | tee "$OUT/stdout.txt"
