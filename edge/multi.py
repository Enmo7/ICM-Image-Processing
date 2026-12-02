"""K streams in one process: one shared batched detector, K stream pipelines.

    .venv/Scripts/python -m edge.multi_cli --alias hik_sos1 pub_bkk11 --loop --seconds 60

Order matters for real time: the VRAM cap and the resource samplers start BEFORE any
model or encoder (idle reading), the detector and every smoother are warmed up BEFORE
any input starts (the first CUDA call costs seconds = hundreds of dropped frames), then
the detector thread, then the streams. The run ends at --seconds (wall clock), when
every input has ended, or on Ctrl-C; every stream is stopped, its encoder flushed, and
out/<name>/<sid>/run.json plus out/<name>/run.json (aggregate) are written.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from edge.batchdetect import SharedDetector
from edge.detect import pick_weights
from edge.metrics import GpuSampler
from edge.multi_metrics import aggregate, stream_stats
from edge.multi_report import report
from edge.nodetect import NoDetector
from edge.plainstats import plain_stats
from edge.plainstream import PlainStream
from edge.nvenc_count import NvencSampler
from edge.smooth import limit_vram
from edge.streams import Stream


def run(a, sources):
    """sources: [(sid, file path or URL)]; returns the aggregate dict."""
    out = Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)
    if not a.no_roi:                       # plain (--no-roi): torch never touches CUDA
        limit_vram(a.vram_gib)             # one cap for the process: all K streams
    (gpu := GpuSampler()).start()
    (nvenc := NvencSampler()).start()
    weights = Path("none") if a.no_roi else Path(a.weights or pick_weights())
    det = NoDetector() if a.no_roi else SharedDetector(weights, a.detect_s, a.imgsz, a.conf)
    # stream i starts i * offset_s into its clip: copies of one clip are not in lockstep
    direct = a.no_roi and not a.plain_relay    # plain: one ffmpeg per stream, no relay
    streams = [PlainStream(sid, src, a, i * a.offset_s) if direct else
               Stream(sid, src, a, det.add_stream(sid), weights.name, i * a.offset_s)
               for i, (sid, src) in enumerate(sources)]
    det.predict([np.zeros((s.h, s.w, 3), np.uint8) for s in streams])     # warm-up batch
    for s in streams:
        s.warm_up()
        print(f"stream {s.sid}: {s.w}x{s.h} @ {s.fps} fps, {a.pix_fmt}, "
              f"{'live' if s.live else 'file'}", flush=True)     # no path/URL printed
    print(f"detector {weights.name}, batch every {a.detect_s} s, imgsz {a.imgsz}; "
          f"{len(streams)} NVENC encoders", flush=True)
    det.start()
    for s in streams:
        s.start()
    t0, stop_reason = time.perf_counter(), "every input ended"
    try:
        while any(s.is_alive() for s in streams):
            if a.seconds and time.perf_counter() - t0 >= a.seconds:
                stop_reason = "time limit (--seconds)"
                break
            time.sleep(0.25)
    except KeyboardInterrupt:
        stop_reason = "KeyboardInterrupt"
    finally:
        for s in streams:
            s.stop()
        for s in streams:
            s.join(timeout=60)
        det.stop()
        det.join(timeout=10)
    wall = time.perf_counter() - t0
    gpu.stop()
    nvenc.stop()
    per = [plain_stats(s) if direct else stream_stats(s) for s in streams]
    for s, p in zip(streams, per):         # frames.json: source seq of each output frame
        (s.out / "run.json").write_text(json.dumps(p, indent=1))
        direct or (s.out / "frames.json").write_text(json.dumps(s.seqs))
    agg = aggregate(a.name, per, det, gpu, nvenc, wall, stop_reason,
                    torch.cuda.max_memory_reserved() / 2 ** 20
                    if torch.cuda.is_initialized() else 0.0)
    agg["settings"] = {"detector": weights.name, "imgsz": a.imgsz, "detect_s": a.detect_s,
                       "vram_cap_gib": a.vram_gib, "cq": a.cq, "roi": not a.no_roi,
                       "pix_fmt": a.pix_fmt, "offset_s": a.offset_s, "clip_s": a.clip_s,
                       "nvdec": not a.no_hwaccel, "plain_path": direct and "ffmpeg only",
                       "gpu_samples": gpu.samples}
    (out / "run.json").write_text(json.dumps(agg, indent=1))
    print(report(agg), flush=True)
    return agg

