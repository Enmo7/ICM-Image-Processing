"""Text summary of a multi-stream run's aggregate dict (edge/multi_metrics.py).

One line per stream, then the shared detector, the machine resources, and the
rules/video_w2.yaml E1 flags. Only stream ids (aliases) are printed, never paths/URLs.
"""


def stream_line(sid, r, ended, reconnects):
    """in/out frames and fps, drops, rate, latency, where the loop waited, end reason."""
    return (f"  {sid:16s} in/out {r['frames_in']}/{r['frames_out']} dropped {r['dropped']}"
            f" unsmoothed {r['unsmoothed']} fps {r['in_fps'] or 0:.2f}/{r['out_fps'] or 0:.2f}"
            f" (src {r['fps']}, input lag {r['input_lag_s'] or 0:.2f} s) {r['kbit_s']:.1f} kbit/s"
            f" (container) close->written p50/p95 "
            f"{r['p50_close_s']}/{r['p95_close_s']} s; p95 ms smooth {r['smooth_ms_p95']} "
            f"write {r['write_ms_p95']} (max {r['smooth_ms_max']}/{r['write_ms_max']}); "
            f"ended: {ended}, reconnects {reconnects}")


def report(agg):
    lines = [f"{agg['name']}: K={agg['k']}, {agg['wall_s']:.1f} s, {agg['stop_reason']} "
             f"[{agg['e1']['label']}]"]
    lines += [stream_line(sid, r, agg["ended"][sid], agg["reconnects"][sid])
              for sid, r in agg["streams"].items()]
    lines.append(f"  detect batch ms p50/p95 {agg['detect_batch_ms_p50']}/"
                 f"{agg['detect_batch_ms_p95']} (n={agg['batches']}, mean size "
                 f"{agg['batch_size_mean']:.2f}, overruns {agg['detect_overruns']})")
    lines.append(f"  CPU {agg['cpu_pct_of_machine']:.2f} % of {agg['cores']} cores; own "
                 f"VRAM peak {agg['own_vram_peak_mib']} MiB (torch {agg['torch_peak_mib']:.0f})"
                 f"; card {agg['card_mib_idle']} -> {agg['card_mib_peak']} MiB; NVENC "
                 f"own {agg['nvenc_sessions_own']}, card peak {agg['nvenc_sessions_card_peak']}")
    e = agg["e1"]
    lines.append("  E1 flags: " + ", ".join(f"{k}={v}" for k, v in e.items() if k != "label"))
    return "\n".join(lines)
