"""Native bitrate of live NVR channels: copy the camera's own stream (no re-encode) for
a fixed media time and count its bytes.

    .venv/Scripts/python scripts/w2/cam_native_rate.py --cams 102 202 402 --seconds 120

Why: the edge pipeline's output rate means little without what the camera already
sends. `-c copy -f hevc` writes the elementary stream (= payload, the week-2 byte
convention, no container) to a pipe that is only counted: no frame is stored anywhere.
`-t` stops at that much MEDIA time, so rate = bytes * 8 / seconds. The channels run at
once (the NVR allows about 3 sub-streams to this machine; main streams are refused while
Uniface holds them). URLs come from edge.camera.channel_url and are never printed;
ffmpeg's stderr goes through mask(). Output: results/w2/live_native_rate.json (ids only).
"""
import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edge.camera import channel_url, mask  # noqa: E402
from edge.ingest import FFMPEG, probe  # noqa: E402


def measure(ch, seconds, out):
    """Fill out[ch] with the stream's size/rate from probe and the counted copy."""
    url = channel_url(ch)
    w, h, fps = probe(url)
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-rtsp_transport",
           "tcp", "-i", url, "-t", str(seconds), "-map", "0:v:0", "-c", "copy",
           "-f", "hevc", "pipe:1"]
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    n = 0
    while chunk := p.stdout.read(1 << 16):
        n += len(chunk)
    err = mask(p.stderr.read().decode("utf-8", "replace"))[-400:]
    p.wait()
    out[f"cam{ch}"] = {"size": [w, h], "fps": fps, "media_s": seconds, "bytes": n,
                       "kbit_s": round(n * 8 / seconds / 1000, 1), "returncode": p.returncode,
                       "wall_s": round(time.perf_counter() - t0, 1), "stderr": err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", nargs="+", required=True)
    ap.add_argument("--seconds", type=int, default=120)
    ap.add_argument("--out", default=str(ROOT / "results" / "w2" / "live_native_rate.json"))
    a = ap.parse_args()
    got = {}
    ts = [threading.Thread(target=measure, args=(c, a.seconds, got)) for c in a.cams]
    [t.start() for t in ts]
    [t.join() for t in ts]
    res = {"measured": time.strftime("%Y-%m-%d %H:%M"), "method": "ffmpeg -c copy -f hevc,"
           " elementary-stream bytes over -t media seconds", "streams": got}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
