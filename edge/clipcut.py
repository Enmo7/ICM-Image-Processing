"""Loop only the first N seconds of a file (--clip-s): a stream-copied cut file.

Why a file and not a cut inside the input: rules/video_w2.yaml uses the first 180 s of
each Hikvision export (hik_sos2 is 417 s). An ffconcat `outpoint` at 180 s, looped with
-stream_loop, was measured on 2026-12-02 (hik_sos2, cut at 20 s, 5-s bins): after the
wrap the timestamps restart ("non monotonically increasing dts") and -re stops pacing
(75-100 fps instead of 25), and in a real 10-min run the input stalled for good after
180 s (w2t_single_plain_hik_sos2_600s: 4502 frames in 600 s). A cut file is an ordinary
file, so the looping already measured flat across the wrap (loopinput.py) applies.
A looped .avi export is remuxed to .mkv even when shorter than N s: in the one-ffmpeg
plain path (plainproc.py) hik_exit (178-s .avi) died at every wrap with exit code 1
(w2t_confirm_plain_hik_k8_600s, 2026-12-02), while the .mkv cuts of the other two
exports looped for 600 s; the relay path never saw it (its encoder re-times frames).
Review 2026-12-02: EVERY looped file now loops a video-only copy (cut to N s when given).
Looping the original .mp4 (video + audio, container duration != video duration) made
ffmpeg drop a frame at some wraps (pub_bkk11 alone, 200 s: 2 drop_frames, at 125.5 and
188.2 s; 7 in the 10-min K=9 run), its video-only copy looped with 0 (scratch, 200 s).

The cut is `-c copy` (no re-encode: the same packets as the source, the first N s of
them; it starts at the source's first key frame, frame 0 of the exports), and is
cached under data/camera/cuts/ (git-ignored, like every pixel) named by the stream's
ALIAS, never the export's file name. Its length is read back, not assumed.
"""
import re
import subprocess
from pathlib import Path

from edge.camera import is_live
from edge.ingest import FFMPEG
from edge.streamio import redact

CUTS = Path(__file__).resolve().parents[1] / "data" / "camera" / "cuts"


def clip_source(source, sid, clip_s, loop, cuts=CUTS):
    """The source to decode: `source` itself when not looped (or live), else a cached
    video-only stream copy of it, cut to its first clip_s s when clip_s is given."""
    if not loop or is_live(source):
        return source
    base = re.sub(r"_\d+$", "", sid)                      # hik_sos1_2 -> hik_sos1
    name = f"{base}_first{clip_s:g}s.mkv" if clip_s else f"{base}_video.mkv"
    out = Path(cuts) / name                                # copies _2, _3 share one cut
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".part.mkv")
        r = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin",
                            "-y", "-i", str(source), *(["-t", f"{clip_s}"] if clip_s else []),
                            "-map", "0:v:0", "-c", "copy", str(tmp)],
                           capture_output=True, timeout=600)
        if r.returncode:                   # no command line in the error: it holds the
            raise RuntimeError(f"cut of <{sid}> failed (code {r.returncode})")  # file name
        tmp.replace(out)
    return str(out)


def prepare(source, sid, a):
    """(source to decode, redact function) of one stream: the --clip-s cut when it
    applies, and stored text cleaned of BOTH the cut's and the original's paths."""
    src = clip_source(source, sid, a.clip_s, a.loop)
    return src, lambda text: redact(redact(text, src, sid), source, sid)
