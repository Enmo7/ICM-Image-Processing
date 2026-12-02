"""run.json of a plain-profile stream (plainstream.PlainStream): the same keys as
multi_metrics.stream_stats, so the aggregate, the report and the E1 flags read both.

What differs and why (plainproc.py): no frame crosses Python, so there is no drop
queue: "dropped" = ffmpeg's own drop_frames (its constant-rate output drops frames whose
timestamps crowd; a slow pipeline makes -re / TCP wait instead), "dup_frames" = frames
ffmpeg repeated to fill timestamp gaps (on a live camera: frames that never arrived),
no smoothing or write stage (None), no detector. frames_in = frames_out = the
frames ffmpeg encoded; in/out fps over the source clock span; input_lag_s = the last
attempt's lag behind its source clock, which is what the E1 `valid` guard reads.
"""
from edge.metrics import pct


def plain_stats(s):
    seg, lat = s.segments, s.latency
    media_s = s.frames / s.fps if s.fps else 0.0
    span = (s.t_last - s.t_first) if s.t_first is not None else 0.0
    fps = (s.frames - 1) / span if span > 0 else None
    return {"sid": s.sid, "settings": s.settings, "ended": s.ended, "wall_s": s.wall,
            "fps": s.fps, "frames_in": s.frames, "frames_out": s.frames,
            "dropped": s.ff["drop_frames"], "dup_frames": s.ff["dup_frames"],
            "unsmoothed": 0, "ingest_s": span, "push_s": span, "in_fps": fps,
            "out_fps": fps, "input_lag_s": s.lags[-1] if s.lags else None,
            "input_lag_s_max": max(s.lags) if s.lags else None,
            "kbit_s": sum(x["bytes"] for x in seg) * 8 / max(media_s, 1e-9) / 1000,
            "segments": seg, "close_to_written_s": lat, "p50_close_s": pct(lat, 50),
            "p95_close_s": pct(lat, 95), "detect_ms": [], "detections": 0,
            "detect_errors": [], "detect_skipped": 0, "reconnects": s.reconnects,
            "gaps": s.gaps, "decoder_err": s.errors, "smooth_ms_p50": None,
            "smooth_ms_p95": None, "smooth_ms_max": None, "write_ms_p50": None,
            "write_ms_p95": None, "write_ms_max": None, "drop_events": []}
