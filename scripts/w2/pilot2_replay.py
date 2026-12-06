"""Proof of the v1 live-drop fix on a replay -> results/pilot2/replay.txt.

    .venv/Scripts/python scripts/w2/pilot2_replay.py --before replay_v1code --after replay_fixed

Both runs: edge.multi_cli --files data/camera/pilot/main{101,201,401,501}_01.mkv
--no-roi --cq 44 (the v1 live command on v1's recordings, real speed, the plain one-
ffmpeg path), `before` with v1's plainproc.py, `after` with the input stamps
regenerated (edge/plaintime.py). Per stream: frames encoded vs the recording's
packets, ffmpeg's drop/dup counters, HEVC payload rate (pilot2_payload.py), and the
number of leading frames whose coded bytes are identical in both runs (framecrc of
the joined payload: the fix must not change the encode until `before` drops a frame).
Also our offline encode of the SAME segment at the same CQ (edge.offline,
data/pilot/dev/enc/cam<ch>_01/plain_cq44.hevc): live path vs offline path, same frames.
"""
import argparse
import json
import subprocess
from pathlib import Path

from e1_report import OUT
from packets import FFMPEG, packet_sizes
from pilot2_payload import kbit_s, payload

ROOT = Path(__file__).resolve().parents[2]
CAMS = ["101", "201", "401", "501"]


def crcs(run, sid):
    """Per-frame CRC of the run's joined payload (concat of its segments, stream copy)."""
    segs = sorted((OUT / run / sid).glob("seg_*.mkv"))
    lst = OUT / run / "crc_list.ffconcat"
    lst.write_text("ffconcat version 1.0\n" + "".join(f"file '{s.resolve().as_posix()}'\n"
                                                       for s in segs))
    out = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-f",
                          "concat", "-safe", "0", "-i", str(lst), "-map", "0:v:0", "-c",
                          "copy", "-bsf:v", "hevc_mp4toannexb", "-f", "framecrc", "-"],
                         capture_output=True, text=True, check=True).stdout
    lst.unlink()
    return [ln.split(",")[5].strip() for ln in out.splitlines() if ln and ln[0] != "#"]


def same_prefix(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    a = ap.parse_args()
    runs = {k: json.loads((OUT / n / "run.json").read_text())["streams"]
            for k, n in (("before", a.before), ("after", a.after))}
    lines = [f"Replay of v1's recordings through the live plain path (edge.multi_cli --files"
             f" ... --no-roi --cq 44); before = v1 code (data/camera/out/{a.before}), after ="
             f" input stamps regenerated (data/camera/out/{a.after}); offline = edge.offline "
             "on the same segment (data/pilot/dev/enc/cam<ch>_01/plain_cq44.hevc)", ""]
    for i, ch in enumerate(CAMS):
        sid, src = f"s{i}", ROOT / "data" / "camera" / "pilot" / f"main{ch}_01.mkv"
        n_src = len(packet_sizes(src, raw_hevc=False))
        off = ROOT / "data" / "pilot" / "dev" / "enc" / f"cam{ch}_01" / "plain_cq44.hevc"
        off_n = len(packet_sizes(off))
        row = [f"  cam{ch} (main{ch}_01.mkv, {n_src} packets; offline CQ 44 "
               f"{kbit_s(off.stat().st_size, off_n):.1f} kbit/s payload over {off_n} frames)"]
        for k, n in (("before", a.before), ("after", a.after)):
            st = runs[k][sid]
            b, f = payload(sorted((OUT / n / sid).glob("seg_*.mkv")), OUT / n)
            row.append(f"    {k:6s}: encoded {st['frames_in']} frames, ffmpeg drop {st['dropped']}"
                       f" dup {st['dup_frames']}; payload {kbit_s(b, f):.1f} kbit/s ({f} "
                       f"frames; container {st['kbit_s']:.1f}); payload live/offline "
                       f"{kbit_s(b, f) / kbit_s(off.stat().st_size, off_n):.3f}")
        c0, c1 = crcs(a.before, sid), crcs(a.after, sid)
        row.append(f"    identical coded frames from the start: {same_prefix(c0, c1)} "
                   f"(before {len(c0)}, after {len(c1)} frames)")
        lines += row
    (ROOT / "results" / "pilot2" / "replay.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
