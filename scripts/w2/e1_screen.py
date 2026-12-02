"""Max-K screen for rules/video_w2.yaml realtime_e1_week2: short runs, K growing.

    .venv/Scripts/python scripts/w2/e1_screen.py --profile plain --res 1080 --ks 1 2 4 6 8
    .venv/Scripts/python scripts/w2/e1_screen.py --profile roi --res hik --ks 1 2 4 --cpu-decode

Profiles: plain (default path), relay (plain via Python, before the fix), roi.
Each K is one scripts/w2/e1_timing.sh run (edge.multi_cli + nvidia-smi log), named
w2t_<profile>[_cpu]_<res>_k<K>_<seconds>s. A screen is NOT an E1 decision (the rule says
10 min); it only finds the K to confirm with one 10-min run. The screen goes on past a
VRAM failure (so the max K "without the 1.5-GB cap" is found too) and stops at the first
REAL-TIME failure: drops, p95 close->written > 2 s, CPU > 60 %, or an invalid run (an
input fell > 2 s behind the clock, or an encoder died: e.g. the NVENC session limit).

Streams: 1080p = the six 1080p public clips in a fixed order (pub_reus is 720p, left
out), repeated for K > 6 (ids _2, ...); hik = the three Hikvision exports, first 180 s
looped (--clip-s 180), repeated. --offset-s staggers copies so they are not in lockstep.
"""
import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "camera" / "out"
STREAMS = {"1080": (["pub_bkk11", "pub_bkk19", "pub_dvo_market", "pub_dvo_barber",
                     "pub_dvo_fbangoy", "pub_hermanus"], 17),
           "hik": (["hik_sos1", "hik_sos2", "hik_exit"], 37)}
# run-name tags: "plain" = one ffmpeg per stream (edge/plainproc.py, 2026-12-02 on);
# "relay" = plain frames through Python, the path of the first screens (w2t_plain_*)
TAGS = {"plain": "plainff", "relay": "plain", "roi": "roi"}


def argv_for(profile, res, k, seconds, cpu_decode):
    """edge.multi_cli arguments of one screen run (everything else = defaults)."""
    names, offset = STREAMS[res]
    args = ["--alias", *[names[i % len(names)] for i in range(k)], "--loop",
            "--clip-s", "180", "--offset-s", str(offset), "--seconds", str(seconds)]
    args += {"plain": ["--no-roi"], "relay": ["--no-roi", "--plain-relay"]}.get(profile, [])
    return args + ([] if cpu_decode else ["--nvdec"])          # multi_cli: CPU default


def verdict(run):
    """(real_time_ok, all_flags_ok) from a run.json; VRAM is the only cap-dependent flag."""
    e = run["e1"]
    rt = e["valid"] and e["zero_drops"] and e["p95_close_ok"] and e["cpu_ok"]
    return rt, rt and e["vram_ok"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=list(TAGS), required=True)
    ap.add_argument("--res", choices=list(STREAMS), required=True)
    ap.add_argument("--ks", type=int, nargs="+", required=True)
    ap.add_argument("--seconds", type=int, default=120)
    ap.add_argument("--cpu-decode", action="store_true", help="software decode (no NVDEC)")
    a = ap.parse_args()
    tag = f"w2t_{TAGS[a.profile]}{'_cpu' if a.cpu_decode else ''}_{a.res}"
    rows = []
    for k in a.ks:
        name = f"{tag}_k{k}_{a.seconds}s"
        cmd = ["bash", "scripts/w2/e1_timing.sh", name, "--",
               *argv_for(a.profile, a.res, k, a.seconds, a.cpu_decode)]
        subprocess.run(cmd, cwd=ROOT, timeout=a.seconds + 600)
        f = OUT / name / "run.json"
        if not f.exists():                     # crashed before writing: a failure
            rows.append({"k": k, "name": name, "run_json": False})
            break
        run = json.loads(f.read_text())
        rt, ok = verdict(run)
        rows.append({"k": k, "name": name, "real_time_ok": rt, "all_ok": ok,
                     "own_vram_peak_mib": run["own_vram_peak_mib"],
                     "cpu_pct": run["cpu_pct_of_machine"], "dropped": run["dropped_total"],
                     "p95_close_s_max": run["p95_close_s_max"], "e1": run["e1"],
                     "nvenc_card_peak": run["nvenc_sessions_card_peak"]})
        print(json.dumps(rows[-1]), flush=True)
        if not rt:
            break
    (OUT / f"{tag}_screen.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
