"""Start a LOOPED file part-way in (multi-stream --offset-s, or a resumed decoder) while
keeping ffmpeg's -re pacing intact.

Why not `-ss AT -stream_loop -1 -re -i clip` (what streamio.resume_cmd did first):
measured 2026-11-30 (scratch, one NVDEC decoder each, yuv420p to a pipe, 5-s bins):
  hik_sos1 from 170 s (181-s clip): 138, 126, 9, then 0 frames for ~45 s after the wrap
  pub_bkk11 from 50 s (62-s clip):  250 frames in 8.2 s, the next 250 took 30 s
  plain loop from 0 (pub_bkk11):    150 per 5 s straight through the wrap at 62 s
After the wrap ffmpeg's input -ss trims every frame earlier than AT again and/or -re
waits on the shifted timestamps, so the stream starves for most of a clip length, and
"K copies with offsets" would have measured stalls, not capacity.

Fix: a two-entry concat list = the clip rotated by AT ([AT, end) then [0, AT)), looped
as a whole. Its length is exactly one clip, timestamps stay continuous, no -ss is
involved: measured 25.2 fps (hik_sos1 at 170 s) and 30.2 fps (pub_bkk11 at 50 s),
flat per 5 s across the wrap. The cut points snap to key frames (concat inpoint), so
the start is approximate (up to one GOP) - fine for staggering copies. A non-looped
file still uses -ss (exact, and it never wraps).
Review 2026-12-02: the list is no longer looped itself but stream-copied ONCE into a
rotated .mkv beside it (remux), and that ordinary file is looped. Looping the list made
ffmpeg's constant-rate output drop ~1 s of frames at every lap (pub_bkk11 from 39.3 s:
29 drop_frames at 62.7 s, one clip length; same with the cut exactly on a key frame),
while the remuxed file looped with 0 drops (scratch, 75 s across the lap).
"""
import subprocess
from pathlib import Path

from edge.ingest import FFMPEG


def rotated_list(source, at, path):
    """Write an ffconcat file playing `source` from `at` s to its end, then 0..at s."""
    q = Path(source).resolve().as_posix().replace("'", "'\\''")     # ffconcat quoting
    Path(path).write_text(f"ffconcat version 1.0\nfile '{q}'\ninpoint {at:.3f}\n"
                          f"file '{q}'\noutpoint {at:.3f}\n", encoding="utf-8")
    return str(path)


def seek_input(cmd, source, at, loop, list_path):
    """cmd (ingest.decoder_cmd of a FILE) made to start `at` s in: a rotated copy (list
    remuxed, see the docstring) when looping (list_path needed), else input -ss. at == 0 -> cmd unchanged.
    (Do not cut a loop's END with an ffconcat outpoint: measured 2026-12-02, after the
    wrap -re stopped pacing (75-100 fps) or the input stalled for good; clipcut.py
    makes a stream-copied cut file instead.)"""
    if not at:
        return cmd
    i = cmd.index("-i")
    if loop:
        if list_path is None:
            raise ValueError("a looped file started part-way needs a concat list path")
        return cmd[:i + 1] + [remux(rotated_list(source, at, list_path))] + cmd[i + 2:]
    return cmd[:i] + ["-ss", f"{at:.3f}"] + cmd[i:]


def remux(list_path):
    """Stream-copy the rotated list into <list>.mkv (no re-encode: same packets) and
    return its path. The error names no file (the list holds the export's name)."""
    out = Path(list_path).with_suffix(".mkv")
    r = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                        "-f", "concat", "-safe", "0", "-i", str(list_path), "-map", "0:v:0",
                        "-c", "copy", str(out)], capture_output=True, timeout=600)
    if r.returncode:
        raise RuntimeError(f"rotated copy failed (code {r.returncode})")
    return str(out)
