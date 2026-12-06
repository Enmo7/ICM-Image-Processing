"""Pilot v2 live check (rules/pilot_v2.yaml "live", separate verdict) -> results/pilot2/live.txt.

    bash scripts/w2/e1_timing.sh pilot2_live -- --cams 101 201 401 501 --no-roi --cq 40 --seconds 600
    .venv/Scripts/python scripts/w2/pilot2_live.py [--run pilot2_live] [--native DIR] [--note TEXT]

After the recorders exited: CQ 40 on the 4 NVR main streams for 10 min, the plain one-
ffmpeg path WITH the v1 drop fix (edge/plaintime.py: regenerated input stamps).
Verdict = the week-1/2 E1 block (e1_report.block: 0 dropped frames, p95 close->written
<= 2 s, CPU <= 60 %, own VRAM <= 1.5 GB; from run.json and nvsmi.csv).
Rate: our live output as HEVC payload (all written segments of a stream joined and
remuxed to an elementary stream, pilot2_payload.py) vs the camera's own stream copied
from the NVR (DIR/main<ch>_<when>.mkv, same payload measure). <when> = `same` when the
NVR accepted 8 connections and the copy ran during the live run (the same minutes);
otherwise `before` and `after` (copies right before and after; the rule's "same
minutes" was then not possible, which --note says). Container rate (run.json kbit_s,
Matroska included) is printed beside it.
"""
import argparse
import json
from pathlib import Path

from e1_report import OUT, block
from pilot2_payload import kbit_s, payload

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results" / "pilot2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="pilot2_live")
    ap.add_argument("--native", default="data/camera/pilot2_native")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    r = json.loads((OUT / a.run / "run.json").read_text())
    nat_dir = ROOT / a.native
    lines = [f"Pilot v2 live check, rules/pilot_v2.yaml (377017e) live block; run {a.run} "
             f"(data/camera/out/{a.run}/run.json, nvsmi.csv, segments); native = the "
             f"camera's stream copied from the NVR ({a.native}/main<ch>_<when>.mkv)",
             *([f"  note: {a.note}"] if a.note else []), "", block(a.run), "",
             "  live payload vs native (kbit/s of HEVC elementary stream over each side's "
             "own frames, frames / 25 fps; container = written .mkv incl. Matroska):"]
    tot = {}
    for sid, st in sorted(r["streams"].items()):
        segs = sorted((OUT / a.run / sid).glob("seg_*.mkv"))
        b, n = payload(segs, OUT / a.run)
        live = kbit_s(b, n, st["fps"])
        tot["live"] = tot.get("live", 0) + live
        row = (f"    {sid}: live {live:.0f} payload ({st['kbit_s']:.0f} container, {n} frames,"
               f" {len(segs)} segments, dropped {st['dropped']}, dup {st['dup_frames']})")
        for f in sorted(nat_dir.glob(f"main{sid[3:]}_*.mkv")):
            nb, nn = payload([f], nat_dir)
            nat, when = kbit_s(nb, nn), f.stem.split("_", 1)[1]
            tot[when] = tot.get(when, 0) + nat
            row += f"; native[{when}] {nat:.0f} ({nn} frames), live/native {live / nat:.3f}"
        lines.append(row)
    lines.append("    total (sum of streams): " + ", ".join(
        f"{k} {v:.0f}" for k, v in tot.items()) + "".join(
        f"; live/native[{k}] {tot['live'] / v:.3f}" for k, v in tot.items() if k != "live"))
    lines.append(f"  reconnects: {r.get('reconnects')}; stop: {r['stop_reason']}")
    (R / "live.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
