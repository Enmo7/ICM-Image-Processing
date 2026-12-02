"""Offline, deterministic version of the edge pipeline, for rate-accuracy curves.

    .venv/Scripts/python -m edge.offline --file CLIP [--seconds 180] --out DIR
        --arm roi:cq26,cq30 --arm idle:cq26 --arm plain:cq26,kbps170 [--boxes B.json]

Same picture path as edge/run.py (same Detector.detect, keep map, Smoother, NVENC
settings), but nothing depends on the wall clock: no -re, no drop queue, and the
detector (yolo26s by default) runs synchronously on every Nth frame, N = round(0.5 s *
fps), its boxes used from that frame on. So two runs give the same bytes (checked
once, see scripts/w2/README.md) and the live pipeline's ideal (zero detection lag) is
what is measured. One decode feeds several encoders (one per arm and quality):
  plain : the frame unchanged (hevc_nvenc only, the anchor)
  roi   : background shrunk x8 outside the keep map (the live default)
  idle  : roi + idle gate (edge/idle.py): x16 when nobody was seen for >= 2 s
Quality `cqQ` = constant quality Q; `kbpsR` = VBR at an average target of R kbit/s
(for the viewing folder: plain at the same average rate as a ROI file).
--boxes: detections are cached in this file; a later pass on the same clip reuses them
(identical boxes, no second detection run). Output: DIR/<arm>_<q>.hevc and a log JSON.
--multi: one encoder process per arm for all its qualities (edge/offline_multi.py).
"""
import json
import time
from pathlib import Path

from edge import boxes as bx
from edge.detect import every_n
from edge.idle import IdleGate
from edge.ingest import probe
from edge.metrics import GpuSampler
from edge.offline_cli import codec_args, parse
from edge.offline_io import Writer, decoder_cmd, es_encoder_cmd, read_frames
from edge.offline_multi import multi_encoder_cmd
from edge.smooth import Smoother, limit_vram


def main(argv=None):
    a = parse(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w, h, fps = probe(a.file)
    every, gop = every_n(fps, 0.5), max(1, round(fps * a.gop_s))
    arms = {m: q.split(",") for m, q in (s.split(":") for s in a.arm)}
    (gpu := GpuSampler()).start()
    cache = Path(a.boxes) if a.boxes else None
    dets = {int(k): v for k, v in json.loads(cache.read_text()).items()} \
        if cache and cache.is_file() else None
    # CUDA (torch) only when needed: a plain-only pass with cached boxes then holds no
    # torch context at all, only NVDEC/NVENC memory (~200 MiB per 2592x1520 encoder)
    if dets is None or {"roi", "idle"} & set(arms):
        limit_vram(a.vram_gib)
    if dets is None:
        from edge.detect import Detector              # loads torch + ultralytics
        det = Detector(a.weights, every, imgsz=a.imgsz, conf=a.conf)
    smooth = {d: Smoother(w, h, down=d) for d in (8, 16)} if {"roi", "idle"} & set(arms) \
        else {}
    gate, log = IdleGate(fps), {}
    if a.multi:          # one encoder process per arm, split to its qualities
        writers = {(m, ",".join(qs)): Writer(multi_encoder_cmd(
            w, h, fps, [(codec_args(q, gop), out / f"{m}_{q}.hevc") for q in qs]),
            out / f"{m}_multi.err") for m, qs in arms.items()}
    else:
        writers = {(m, q): Writer(es_encoder_cmd(w, h, fps, codec_args(q, gop),
                                                 out / f"{m}_{q}.hevc"), out / f"{m}_{q}.err")
                   for m, qs in arms.items() for q in qs}
    t0, n, people = time.perf_counter(), 0, []
    for i, frame in enumerate(read_frames(decoder_cmd(a.file, a.seconds), w, h)):
        if i % every == 0:
            people = dets[i] if dets is not None else det.detect(frame)
            log[i] = people
            gate.update(i, people)
        down = gate.factor(i)
        keep = bx.keep_map([p[:4] for p in people], w, h)
        data = {"plain": frame.tobytes()} if "plain" in arms else {}
        data |= {"roi": smooth[8](frame, keep).tobytes()} if "roi" in arms else {}
        data |= {"idle": smooth[down](frame, keep).tobytes()} if "idle" in arms else {}
        for (m, _), wr in writers.items():
            wr.put(data[m])
        n = i + 1
    for wr in writers.values():
        wr.close()
    gpu.stop()
    if cache and dets is None:
        cache.write_text(json.dumps(log))
    stats = {"source_frames": n, "size": [w, h], "fps": fps, "detect_every": every,
             "gop": gop, "weights": Path(a.weights).name, "imgsz": a.imgsz, "conf": a.conf,
             "boxes_cached": dets is not None,
             "arms": arms, "written": {f"{m}_{q}": wr.frames for (m, qs), wr in writers.items()
                         for q in qs.split(",")},
             "idle": gate.summary(), "wall_s": time.perf_counter() - t0,
             "gpu_own_peak_mib": gpu.own_peak, "seconds": a.seconds}
    (out / a.log).write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: stats[k] for k in ("source_frames", "wall_s", "gpu_own_peak_mib")}))


if __name__ == "__main__":
    main()
