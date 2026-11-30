"""The live edge pipeline: ingest -> detect (every Nth) -> GPU smoothing ROI -> NVENC.

    .venv/Scripts/python -m edge.run --camera                      # the live camera
    .venv/Scripts/python -m edge.run --file CLIP --seconds 180 --loop   # replay, -re

--camera reads ICM_CAMERA_URL from config/camera.local.env and never prints it.
Output (private, git-ignored): data/camera/out/<name>/seg_*.mkv + seg_*.json sidecars,
frames.json (source seq of every output frame), run.json (metrics), encoder.log.
Threads: pipe reader, detector, segment watcher; this loop only smooths and writes.
Unknown boxes (no detection yet, detector failed or hung) -> the frame goes out sharp,
never blurred blind; `unsmoothed` in run.json counts those frames.
"""
import contextlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from edge import boxes as bx
from edge.camera import camera_url, mask
from edge.cli import parse, run_settings
from edge.detect import Detector, every_n, pick_weights
from edge.dropqueue import DropQueue
from edge.encode import encoder_cmd, start_encoder
from edge.ingest import Ingest, decoder_cmd, probe
from edge.metrics import GpuSampler, summary
from edge.segments import SegmentWatcher
from edge.smooth import Smoother, limit_vram


def main():
    a = parse()
    source = camera_url() if a.camera else a.file
    out = Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)
    w, h, fps = probe(source)
    limit_vram(a.vram_gib)
    (gpu := GpuSampler()).start()            # idle reading BEFORE models/encoders load
    weights = pick_weights()
    det = Detector(weights, every_n(fps, a.detect_s), conf=a.conf)
    smooth = Smoother(w, h, down=a.down)
    # warm up BEFORE the stream: the first call's CUDA set-up (~3 s) would drop ~90 frames
    det.detect(blank := np.zeros((h, w, 3), np.uint8))
    smooth(blank, bx.keep_map([(0, 0, w / 4, h / 4)], w, h))
    settings = run_settings(a, mask(source), w, h, fps, weights.name, det.every)
    print("settings", json.dumps(settings), flush=True)
    enc, log = start_encoder(encoder_cmd(w, h, fps, out, a.cq, a.gop_s, a.seg_s,
                                         a.seg_format), out / "encoder.log")
    pushed_at, seqs, unsmoothed, ended = [], [], 0, "end of input"
    (watch := SegmentWatcher(enc.stdout, out, fps, settings, pushed_at, det.log)).start()
    q = DropQueue(a.queue)
    ing = Ingest(decoder_cmd(source, not a.no_hwaccel, a.seconds, a.loop), w, h, q)
    t0 = time.perf_counter()
    det.start()
    ing.start()
    try:
        while (item := q.get(timeout=30)) is not None:
            seq, _, frame = item
            i = len(seqs)
            det.offer(i, frame)                     # every N frames, on its own thread
            people = det.boxes_for(i, a.max_age_s * fps)     # None: unknown -> keep it sharp
            unsmoothed += people is None and not a.no_roi
            if people is not None and not a.no_roi:
                keep = bx.keep_map([p[:4] for p in people], w, h, **a.box_args)
                frame = smooth(frame, keep)
            enc.stdin.write(frame.tobytes())
            pushed_at.append(time.perf_counter())
            seqs.append(seq)
        ended = ended if q.closed else "no frame for 30 s (stream stalled)"
    except (KeyboardInterrupt, BrokenPipeError) as e:   # Ctrl-C, or the encoder died
        ended = type(e).__name__
    finally:
        ing.stop()
        det.stop()
        with contextlib.suppress(OSError):      # a dead encoder must not hide run.json
            enc.stdin.close()
        enc.wait()
        watch.join(timeout=10)
        log.close()
    wall = time.perf_counter() - t0
    gpu.stop()
    stats = {"settings": settings, "ended": ended, "wall_s": wall, "fps": fps,
             "frames_in": ing.frames, "frames_out": len(seqs), "dropped": q.dropped,
             "ingest_s": ing.span(), "unsmoothed": unsmoothed, "detect_errors": det.errors,
             "push_s": pushed_at[-1] - pushed_at[0] if pushed_at else 0.0,
             "segments": watch.segments, "close_to_written_s": watch.latency_s,
             "detect_ms": det.latency_ms, "detect_skipped": det.skipped,
             "gpu_idle": gpu.baseline, "gpu_peak": gpu.peak, "gpu_own_peak": gpu.own_peak,
             "cores": gpu.cores, "cpu_s": sum(gpu.cpu_by_pid.values()),
             "decoder_err": ing.stderr[-2000:],
             "torch_peak_mib": torch.cuda.max_memory_reserved() / 2 ** 20}
    (out / "frames.json").write_text(json.dumps(seqs))
    (out / "run.json").write_text(json.dumps(stats, indent=1))
    print(summary(stats), flush=True)


if __name__ == "__main__":
    main()
