"""Pilot v2 live check, camera side: the NVR's own main streams copied while (or right
before / after) our live run, for the live-vs-native rate (pilot2_live.py).

    .venv/Scripts/python scripts/w2/pilot2_native.py test                 # 5th, then 8 connections?
    .venv/Scripts/python scripts/w2/pilot2_native.py copy --when same --seconds 620

The NVR allows only a few connections (memory: main streams refused while another
client held them) and our live run holds 4, so "the same minutes" needs 8 at once.
test: opens the 4 main streams by stream copy (20 s), then ONE extra connection (a 5th,
to main101); only if that one delivers frames, 3 more (8 in all). A connection counts
as accepted when its file holds >= 2 s of frames. Prints the verdict; nothing kept
(test files deleted). copy: the 4 main streams for --seconds, stream copy (no
re-encode: the camera's exact bytes) to data/camera/pilot2_native/main<ch>_<when>.mkv,
when = same | before | after. URLs are built by edge.camera.channel_url and never
printed; ffmpeg's messages are masked. Media stays under data/ (employees in view).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edge.camera import channel_url, mask                      # noqa: E402
from edge.ingest import FFMPEG                                  # noqa: E402
from packets import packet_sizes                                # noqa: E402

CHANNELS = ["101", "201", "401", "501"]
OUT = ROOT / "data" / "camera" / "pilot2_native"


def start(ch, path, seconds):
    """ffmpeg copying one NVR channel's video to `path` for `seconds` (TCP)."""
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
           "-rtsp_transport", "tcp", "-i", channel_url(ch), "-t", f"{seconds}",
           "-map", "0:v:0", "-c", "copy", "-f", "matroska", str(path)]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def frames_in(path):
    """Video packets in a finished file (0 if missing or unreadable)."""
    try:
        return len(packet_sizes(path, raw_hevc=False))
    except (subprocess.CalledProcessError, FileNotFoundError):
        return 0


def finish(procs):
    """Wait for every copy; masked stderr of the ones that failed."""
    errs = {}
    for name, p in procs.items():
        _, err = p.communicate(timeout=900)
        if p.returncode:
            errs[name] = mask(err.decode("utf-8", "replace"))[-300:]
    return errs


def test():
    OUT.mkdir(parents=True, exist_ok=True)
    files = {f"{ch}": OUT / f"test_{ch}.mkv" for ch in CHANNELS}
    procs = {k: start(k, f, 20) for k, f in files.items()}
    time.sleep(6)                          # the 4 are up (as the 4 recorders were)
    files["extra1"] = OUT / "test_extra1.mkv"
    procs["extra1"] = start("101", files["extra1"], 8)
    errs = finish({"extra1": procs.pop("extra1")})
    ok = frames_in(files["extra1"]) >= 50
    print("5th connection:", "accepted" if ok else f"refused {errs}", flush=True)
    if ok:                                  # 6th-8th while the 4 still run
        for i, ch in enumerate(CHANNELS[1:], start=2):
            files[f"extra{i}"] = OUT / f"test_extra{i}.mkv"
            procs[f"extra{i}"] = start(ch, files[f"extra{i}"], 6)
    errs = finish(procs)
    got = {k: frames_in(f) for k, f in files.items()}
    print("frames per connection:", got, "errors:", errs)
    print("VERDICT: 8 connections", "accepted" if ok and min(got.values()) >= 50
          else "NOT accepted")
    for f in files.values():
        f.unlink(missing_ok=True)


def copy(when, seconds):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    errs = finish({ch: start(ch, OUT / f"main{ch}_{when}.mkv", seconds) for ch in CHANNELS})
    print(f"copy {when}: {time.strftime('%H:%M:%S', time.localtime(t0))} -> "
          f"{time.strftime('%H:%M:%S')}", {ch: frames_in(OUT / f"main{ch}_{when}.mkv")
                                           for ch in CHANNELS}, "errors:", errs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["test", "copy"])
    ap.add_argument("--when", choices=["same", "before", "after"], default="same")
    ap.add_argument("--seconds", type=float, default=620)
    a = ap.parse_args()
    test() if a.mode == "test" else copy(a.when, a.seconds)
