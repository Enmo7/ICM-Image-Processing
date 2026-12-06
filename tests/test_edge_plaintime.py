"""edge/plaintime.py: the plain one-ffmpeg path keeps every decoded frame even when the
source's timestamps run fast (pilot v1's live drops, see plaintime.py for the cause).

The end-to-end test runs the real ffmpeg (imageio_ffmpeg) on a tiny synthetic clip of
4000 frames stamped 39.95 ms apart (ffmpeg still reads it as 25 fps / 25 tbr, like the
NVR's 39.99 ms, only 4x faster to drift): the command of plainproc.plain_cmd, with a
CPU encoder (mpeg4) in place of hevc_nvenc so no GPU is needed. Without the input -r
the constant-rate output drops frames (the v1 command); with it, all 4000 come out.
"""
import subprocess
from pathlib import Path

from edge.encode import encoder_cmd
from edge.ingest import FFMPEG, decoder_cmd
from edge.plaintime import encoder_fps, regen_input_ts
from edge.plainproc import plain_cmd


def test_input_rate_goes_before_the_last_input():
    head = ["ff", "-re", "-f", "concat", "-i", "list.ffconcat", "-an"]
    assert regen_input_ts(head, "25.0") == ["ff", "-re", "-f", "concat", "-r", "25.0",
                                            "-i", "list.ffconcat", "-an"]
    assert regen_input_ts(["ff", "-i", "a", "-i", "b"], 30)[3:5] == ["-r", "30"]
    enc = encoder_cmd(64, 48, 25.0, Path("."))
    assert encoder_fps(enc) == "25.0"


def fast_clip(path, n=4000, step_ms=39.95):
    """n frames stamped step_ms apart (1-ms time base), kept as stamped (passthrough)."""
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", "testsrc=size=32x32:rate=25", "-frames:v", str(n), "-vf",
                    f"settb=1/1000,setpts=round(N*{step_ms})", "-fps_mode", "passthrough",
                    "-c:v", "mpeg4", "-f", "matroska", str(path)], check=True)


def run_counts(cmd):
    """(frames encoded, drop_frames) from the last -progress block of ffmpeg."""
    err = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True,
                         timeout=60).stderr.decode("utf-8", "replace")
    last = {}
    for line in err.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            last[k.strip()] = v.strip()
    return int(last["frame"]), int(last["drop_frames"])


def test_plain_path_keeps_every_frame_of_a_fast_stamped_source(tmp_path):
    src = tmp_path / "fast.mkv"
    fast_clip(src)
    dec = [x for x in decoder_cmd(src, False, None, False, "yuv420p") if x != "-re"]
    enc = encoder_cmd(32, 32, 25.0, tmp_path, cq=30, pix_fmt="yuv420p")
    i, j = enc.index("-c:v"), enc.index("-f", enc.index("-c:v"))
    enc = enc[:i] + ["-c:v", "mpeg4", "-pix_fmt", "yuv420p"] + enc[j:]   # CPU, no NVENC
    fixed = plain_cmd(dec, enc)
    k = fixed.index("-r")
    assert fixed[k + 1] == "25.0" and fixed[k + 2] == "-i"
    old = fixed[:k] + fixed[k + 2:]                    # the v1 command (no input -r)
    frames, dropped = run_counts(old)
    assert dropped > 0 and frames < 4000               # the cause, reproduced
    for f in tmp_path.glob("seg_*"):
        f.unlink()
    assert run_counts(fixed) == (4000, 0)              # every frame, none dropped
