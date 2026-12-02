"""Text block of timing runs for results/w2/realtime_e1.txt, copied from their files.

    .venv/Scripts/python scripts/w2/e1_report.py w2t_plain_hik_k1_600s w2t_plain_1080_k6_120s
    .venv/Scripts/python scripts/w2/e1_report.py --short NAME ...    (one line per run)

Why a script: every number in the results file must come from a run.json (or the
nvidia-smi log beside it) that the line names, with no hand copying. Per run: profile
(ROI or plain, detector, decode), K, length, the E1 flags of edge/multi_metrics.py,
the worst stream (drops, p95 close->written, input lag), CPU, own VRAM peak, what the
REST of the card held during the run (card total - own, from the same 2-s samples:
Uniface and any other program), and nvidia-smi's own 5-s samples (GPU / NVENC / NVDEC
load, NVENC sessions on the card).
"""
import csv
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "data" / "camera" / "out"


def nvsmi(run_dir):
    """max / mean of nvidia-smi's samples: memory, gpu %, enc %, dec %, sessions."""
    f = run_dir / "nvsmi.csv"
    rows = [r for r in csv.reader(f.open()) if len(r) == 6] if f.exists() else []
    if not rows:
        return "no nvidia-smi log"
    cols = list(zip(*[[float(x) for x in r[1:]] for r in rows]))
    names = ("card MiB", "GPU %", "NVENC %", "NVDEC %", "sessions")
    return ", ".join(f"{n} mean {sum(c) / len(c):.0f} max {max(c):.0f}"
                     for n, c in zip(names, cols)) + f" (n={len(rows)} x 5 s)"


def dups(st):
    """ffmpeg's dup_frames (one-ffmpeg plain path, since the 2026-12-02 review; older runs
    did not record them: "n/r")."""
    d = [x.get("dup_frames") for x in st]
    return " (ffmpeg dups n/r)" if None in d else f" (ffmpeg dups {sum(d)})"


def block(name):
    run_dir = OUT / name
    r = json.loads((run_dir / "run.json").read_text())
    s, e = r["settings"], r["e1"]
    prof = (f"ROI {s['detector']} imgsz {s['imgsz']}" if s["roi"] else "plain (no detector)")
    st = r["streams"].values()
    others = [c - o for _, c, o in s.get("gpu_samples", []) if c and o]
    lines = [f"{name}: {prof}, {'NVDEC' if s.get('nvdec', True) else 'CPU'} decode, "
             f"CQ {s['cq']}, K={r['k']}, {r['wall_s']:.1f} s [{e['label']}], "
             f"stop: {r['stop_reason']}",
             "  E1: " + ", ".join(f"{k}={v}" for k, v in e.items() if k != "label"),
             f"  drops total {r['dropped_total']}{'' if s['roi'] else dups(st)}; p95 close->written max "
             f"{r['p95_close_s_max']} s; input lag max "
             f"{max(x['input_lag_s'] for x in st if x['input_lag_s'] is not None):.2f} s; "
             f"in fps min {min(x['in_fps'] or 0 for x in st):.2f}; unsmoothed "
             f"{sum(x['unsmoothed'] for x in st)}; output kbit/s per stream "
             + " ".join(f"{x['kbit_s']:.0f}" for x in st),
             f"  CPU {r['cpu_pct_of_machine']:.2f} % of {r['cores']} cores; own VRAM peak "
             f"{r['own_vram_peak_mib']:.1f} MiB (torch {r['torch_peak_mib']:.0f}); card "
             f"{r['card_mib_idle']} -> {r['card_mib_peak']} MiB; other programs "
             + (f"{min(others):.0f}-{max(others):.0f} MiB" if others else "n/a")
             + f"; NVENC own {r['nvenc_sessions_own']}, card peak "
             f"{r['nvenc_sessions_card_peak']}"]
    if s["roi"]:
        lines.append(f"  detector batch ms p50/p95 {r['detect_batch_ms_p50']}/"
                     f"{r['detect_batch_ms_p95']} (n={r['batches']}, mean size "
                     f"{r['batch_size_mean']:.2f}, overruns {r['detect_overruns']})")
    lines.append("  nvidia-smi: " + nvsmi(run_dir))
    return "\n".join(lines)


def short(name):
    """One screen line: K, real-time flags, worst stream, CPU, own VRAM, NVENC."""
    r = json.loads((OUT / name / "run.json").read_text())
    e, st = r["e1"], r["streams"].values()
    lag = max(x["input_lag_s"] for x in st if x["input_lag_s"] is not None)
    rt = e["valid"] and e["zero_drops"] and e["p95_close_ok"] and e["cpu_ok"]
    return (f"  K={r['k']:<3d} {'real time' if rt else 'FAILS    '} vram_ok={e['vram_ok']!s:5s}"
            f" drops {r['dropped_total']:<5d} p95 {r['p95_close_s_max']:.2f} s, lag max "
            f"{lag:.2f} s, CPU {r['cpu_pct_of_machine']:.1f} %, own VRAM "
            f"{r['own_vram_peak_mib']:.0f} MiB, NVENC card peak "
            f"{r['nvenc_sessions_card_peak']}  ({name})")


if __name__ == "__main__":
    brief = sys.argv[1:2] == ["--short"]
    print("\n".join((short if brief else block)(n) for n in sys.argv[1 + brief:]))
