"""Metrics of a multi-stream run: per-stream run.json, the aggregate, NVENC sessions.

Per stream the keys of the single-stream run.json are kept (frames, dropped, segments,
close->written, detection latency...) so the same reading applies; resources are one
process, so they exist only in the aggregate: own CPU share of the machine, own GPU
memory peak (python + every ffmpeg child, Windows counter, gpumem.py), torch peak.
`e1` repeats rules/video_w2.yaml realtime_e1_week2 per run, as a convenience for the
timing runs; a run shorter than 600 s is labelled smoke and decides nothing.
"""
from edge.metrics import pct

# "1.5 GB" read strictly as 1.5e9 bytes (1430.5 MiB); the 1.5 GiB reading is also kept.
# lag_s: validity guard (not a rule threshold): input may fall behind the source clock by
# at most the rule's own 2.0-s latency budget (98 % of the rate allowed 12 s in 600 s)
E1 = {"seconds": 600, "dropped": 0, "p95_close_s": 2.0, "cpu_pct": 60.0,
      "vram_mib": 1.5e9 / 2 ** 20, "vram_mib_gib_reading": 1536.0, "lag_s": 2.0}


def stream_stats(s):
    """Per-stream dict (streams.Stream after join), single-stream keys + reconnects."""
    seg, lat, ing = s.watch.segments, s.watch.latency_s, s.ing
    media_s = len(s.seqs) / s.fps if s.fps else 0.0
    ingest_s = (ing.t_last - ing.t_first) if ing.t_first else 0.0
    push_s = s.pushed_at[-1] - s.pushed_at[0] if len(s.pushed_at) > 1 else 0.0
    return {"sid": s.sid, "settings": s.settings, "ended": s.ended, "wall_s": s.wall,
            "fps": s.fps, "frames_in": ing.frames, "frames_out": len(s.seqs),
            "dropped": s.q.dropped, "unsmoothed": s.unsmoothed, "ingest_s": ingest_s,
            "push_s": push_s, "in_fps": (ing.frames - 1) / ingest_s if ingest_s else None,
            "out_fps": (len(s.seqs) - 1) / push_s if push_s else None,
            "input_lag_s": ingest_s - (ing.frames - 1) / s.fps if ingest_s else None,
            "kbit_s": sum(x["bytes"] for x in seg) * 8 / max(media_s, 1e-9) / 1000,
            "segments": seg, "close_to_written_s": lat, "p50_close_s": pct(lat, 50),
            "p95_close_s": pct(lat, 95), "detect_ms": s.view.latency_ms,
            "detections": len(s.view.log), "detect_errors": s.view.errors,
            "detect_skipped": 0, "reconnects": ing.reconnects, "gaps": ing.gaps,
            "decoder_err": s.redact(ing.stderr[-2000:]), **stage_pcts(s.stage_ms),
            "drop_events": [(q, round(t - s.t0, 2)) for q, t in ing.drops[:200]]}


def stage_pcts(stage_ms):
    """p50/p95 ms of the loop's two stages: tells a timing run WHY a stream fell behind
    (smoothing = GPU contention; write = the encoder/NVENC not keeping up)."""
    out = {}
    for j, name in enumerate(("smooth", "write")):
        v = [1000 * x[j] for x in stage_ms]
        out.update({f"{name}_ms_p50": pct(v, 50), f"{name}_ms_p95": pct(v, 95),
                    f"{name}_ms_max": round(max(v), 1) if v else None})
    return out


def aggregate(name, per, det, gpu, nvenc, wall, stop_reason, torch_peak_mib):
    """The run-level dict; per = [stream_stats(...)], det = batchdetect.SharedDetector."""
    cpu = 100 * sum(gpu.cpu_by_pid.values()) / (wall * gpu.cores)
    p95s = [p["p95_close_s"] for p in per if p["p95_close_s"] is not None]
    agg = {"name": name, "k": len(per), "wall_s": wall, "stop_reason": stop_reason,
           "dropped_total": sum(p["dropped"] for p in per),
           "p95_close_s_max": max(p95s) if p95s else None,
           "detect_batch_ms_p50": pct(det.batch_ms, 50),
           "detect_batch_ms_p95": pct(det.batch_ms, 95), "batches": len(det.batch_ms),
           "batch_size_mean": sum(det.batch_sizes) / max(len(det.batch_sizes), 1),
           "detect_overruns": det.overruns, "cpu_pct_of_machine": cpu, "cores": gpu.cores,
           "own_vram_peak_mib": gpu.own_peak, "torch_peak_mib": torch_peak_mib,
           "card_mib_idle": gpu.baseline, "card_mib_peak": gpu.peak,
           "nvenc_sessions_own": len(per), "nvenc_sessions_card_peak": nvenc.peak,
           "ended": {p["sid"]: p["ended"] for p in per},
           "reconnects": {p["sid"]: p["reconnects"] for p in per},
           "streams": {p["sid"]: {k: p.get(k) for k in ("frames_in", "frames_out", "dropped",
                                                    "unsmoothed", "in_fps", "out_fps",
                                                    "kbit_s", "p50_close_s", "p95_close_s",
                                                    "fps", "input_lag_s", "smooth_ms_p95",
                                                    "write_ms_p95", "dup_frames",
                                                    "smooth_ms_max", "write_ms_max")}
                       for p in per}}
    agg["e1"] = e1_check(per, cpu, gpu.own_peak, wall, stop_reason)
    return agg


def e1_check(per, cpu, own_vram, wall, stop_reason):
    """rules/video_w2.yaml realtime_e1_week2, per run. `valid` guards the premise "K
    streams at real speed for 10 min": every stream ran to the time limit and its input
    ended <= 2 s behind the source clock (a starved reader makes ffmpeg -re wait instead
    of dropping, so "0 dropped" alone would pass a run that fell behind)."""
    p95s = [p["p95_close_s"] for p in per]
    c = {"label": "E1-length" if wall >= E1["seconds"] else "smoke (not E1)",
         "zero_drops": all(p["dropped"] == E1["dropped"] for p in per),
         "p95_close_ok": all(x is not None and x <= E1["p95_close_s"] for x in p95s),
         "cpu_ok": cpu <= E1["cpu_pct"],
         "vram_ok": own_vram is not None and own_vram <= E1["vram_mib"],
         "vram_ok_gib_reading": own_vram is not None and
         own_vram <= E1["vram_mib_gib_reading"],
         "valid": stop_reason.startswith("time limit") and
         all(p["ended"] == "stopped" and p["input_lag_s"] is not None and
             p["input_lag_s"] <= E1["lag_s"] for p in per)}
    c["pass"] = (c["label"] == "E1-length" and c["valid"] and c["zero_drops"] and
                 c["p95_close_ok"] and c["cpu_ok"] and c["vram_ok"])
    return c
