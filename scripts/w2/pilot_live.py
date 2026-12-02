"""Pilot live check (rules/pilot_v1.yaml report_only) -> results/pilot/live.txt.

    bash scripts/w2/e1_timing.sh pilot_live -- --cams 101 201 401 501 --no-roi --cq C --seconds 600
    .venv/Scripts/python scripts/w2/pilot_live.py [--run pilot_live]

The chosen plain profile on the 4 NVR main streams for 10 min (edge.multi_cli, one
ffmpeg per stream, CPU decode, hevc_nvenc, 10-s GOP), run only after the recorders had
exited (the NVR allows a few connections) and with nothing else of ours on the GPU.
Text: e1_report.block (week-1/2 E1 flags, drops, p95 close->written, CPU, own VRAM,
nvidia-smi samples), all from data/camera/out/<run>/run.json and nvsmi.csv; then our
live output rate per stream (run.json kbit_s: bytes of the written segments, Matroska
included) vs the camera's native rate measured on the recordings (camera_rates.json
of dev and test: elementary-stream bytes over the same media seconds).
Not the same minutes: the live run is later than the recording (scenes differ).
"""
import argparse
import json
from pathlib import Path

from e1_report import OUT, block

R = Path(__file__).resolve().parents[2] / "results" / "pilot"


def native():
    """{camera: kbit/s} over the dev + test recordings, and the files read."""
    b, s, files = {}, {}, []
    for split in ("dev", "test"):
        f = R / split / "camera_rates.json"
        if not f.is_file():
            continue
        files.append(f"{split}/camera_rates.json")
        for alias, v in json.loads(f.read_text())["videos"].items():
            cam = alias.rsplit("_", 1)[0]
            b[cam] = b.get(cam, 0) + v["bytes"]
            s[cam] = s.get(cam, 0) + v["frames"] / v["fps"]
    return {c: b[c] * 8 / s[c] / 1000 for c in b}, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="pilot_live")
    a = ap.parse_args()
    r = json.loads((OUT / a.run / "run.json").read_text())
    nat, files = native()
    lines = [f"Pilot live check, rules/pilot_v1.yaml report_only; run {a.run} "
             f"(data/camera/out/{a.run}/run.json, nvsmi.csv); native rates from "
             f"{', '.join(files)}", "", block(a.run), "",
             "  live output vs native (kbit/s; live = written segments incl. Matroska, "
             "native = camera elementary stream on the recordings, other minutes):"]
    for sid, st in sorted(r["streams"].items()):
        n = nat.get(sid)
        lines.append(f"    {sid}: live {st['kbit_s']:.0f}, native "
                     + (f"{n:.0f}, live/native {st['kbit_s'] / n:.3f}" if n else "n/a")
                     + f"; frames in/out {st['frames_in']}/{st['frames_out']}, dropped "
                     f"{st['dropped']}, in fps {st['in_fps']:.2f}")
    tot_l = sum(st["kbit_s"] for st in r["streams"].values())
    tot_n = sum(nat.get(s, 0) for s in r["streams"])
    if tot_n:
        lines.append(f"    total: live {tot_l:.0f}, native {tot_n:.0f}, live/native "
                     f"{tot_l / tot_n:.3f}")
    lines.append(f"  reconnects: {r.get('reconnects')}; stop: {r['stop_reason']}")
    (R / "live.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
