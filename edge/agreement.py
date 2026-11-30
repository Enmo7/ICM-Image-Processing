"""Are the people still there? Judge detector on original vs coded frames.

    .venv/Scripts/python -m edge.agreement --clip CLIP --test edge=RUN_DIR b=X.hevc --out J

For every `every`-th output frame: run the judge (YOLO11m by default; add a second
with --judge) on the ORIGINAL frame and on the DECODED frame, and report matched
recall at IoU 0.5 (match.py) per COCO size bin. Two reference thresholds: conf >= 0.5
(people the judge is sure of) and >= 0.25; the coded side always uses 0.25, so a
person who only drops a little in confidence is not counted as lost.

Mapping: a run folder's frames.json gives the source seq of each output frame (drops
cannot misalign); a plain .hevc maps 1:1. Caveat: YOLO11m is both the encoder-side
detector here and a judge, which flatters the ROI; YOLO26m is the fairer judge.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from edge.ingest import FFMPEG, probe
from edge.match import recall_by_bin
from edge.smooth import limit_vram


def frames(input_args, w, h):
    """Yield every decoded BGR frame of an ffmpeg input."""
    p = subprocess.Popen([FFMPEG, "-hide_banner", "-loglevel", "error", *input_args,
                          "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
                         stdout=subprocess.PIPE, bufsize=w * h * 12)
    while len(buf := p.stdout.read(w * h * 3)) == w * h * 3:
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    p.wait()


def test_input(path):
    """(ffmpeg input args, output->source index map or None) of a run dir or file.

    .ts segments join byte-wise (concat: protocol). .mkv ones need the concat DEMUXER
    (one decoder across files, so a segment starting on a P-frame decodes) and
    -fps_mode passthrough (output option): the constant-rate pipe duplicated frames
    at .mkv joins. The demuxer on .ts spams 'PPS id out of range', hence two paths."""
    path = Path(path)
    if path.is_dir():
        segs = sorted(s for s in path.glob("seg_*") if s.suffix in (".ts", ".mkv"))
        seq = json.loads((path / "frames.json").read_text())
        if segs and segs[0].suffix == ".ts":
            return ["-i", "concat:" + "|".join(map(str, segs))], seq
        (lst := path / "segments.ffconcat").write_text(
            "".join(f"file '{s.name}'\n" for s in segs))
        return ["-f", "concat", "-safe", "0", "-i", str(lst), "-fps_mode", "passthrough"], seq
    return ["-f", "hevc", "-i", str(path)], None


def boxes(model, frame, conf):
    r = model.predict(frame, imgsz=640, conf=conf, classes=[0], device=0, verbose=False)
    return r[0].boxes.xyxy.float().cpu().numpy(), r[0].boxes.conf.float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--every", type=int, default=30)
    ap.add_argument("--test", nargs="+", required=True, help="name=path")
    ap.add_argument("--judge", nargs="+", default=["F:/New Try Uniface/yolo11m.pt"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    w, h, _ = probe(a.clip)
    limit_vram(1.5)                      # shared card
    ref_src = ["-stream_loop", "-1", "-i", a.clip, "-t", f"{a.seconds}"]
    ref = {i: f.copy() for i, f in enumerate(frames(ref_src, w, h)) if i % a.every == 0}
    report = {}
    for jpath in a.judge:
        model = YOLO(jpath)
        ref_det = {i: boxes(model, f, 0.25) for i, f in ref.items()}
        for spec in a.test:
            name, path = spec.split("=", 1)
            args, seq = test_input(path)
            pairs = {0.5: [], 0.25: []}
            for j, f in enumerate(frames(args, w, h)):
                if seq is not None and j >= len(seq):     # more frames than written
                    raise RuntimeError(f"{name}: decoded frame {j} not in frames.json")
                src = seq[j] if seq else j
                if src in ref_det:
                    tb = boxes(model, f, 0.25)[0]
                    rb, rc = ref_det[src]
                    for thr in pairs:
                        pairs[thr].append((rb[rc >= thr], tb))
            key = f"{Path(jpath).stem}/{name}"
            report[key] = {"frames": len(pairs[0.5]),
                           **{str(t): recall_by_bin(p) for t, p in pairs.items()}}
            print(key, json.dumps(report[key]), flush=True)
    Path(a.out).write_text(json.dumps({"settings": vars(a), "recall": report}, indent=1))


if __name__ == "__main__":
    main()
