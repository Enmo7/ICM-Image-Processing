"""q3 holdout, step 0: join each camera's first two 5-min recording segments into one
10-min source (rules/video_w2_q3.yaml report_only "holdout").

    .venv/Scripts/python scripts/w2/q3_holdout_src.py

Input: data/camera/rec/sub{102,402,502}_{00,01}.mkv (NVR sub-streams recorded on
2026-12-01 by ffmpeg -c copy -f segment, 300 s per segment). Output (private, under
data/, never tracked): data/w2h/src/cam<id>.mkv, joined by stream copy with the concat
demuxer (no re-encoding: the encoder sees the camera's own pictures), and the alias map
data/w2h/sources.local.json that scripts/w2/sources.py reads when W2_SET=holdout.
Refuses a segment that is still growing (the recorder writes _NN in turn: _00 and _01
are final once _02 exists, and their size must not change over 5 s).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edge.ingest import FFMPEG                                  # noqa: E402

REC, OUT = ROOT / "data" / "camera" / "rec", ROOT / "data" / "w2h"
CAMS = {"cam102": "sub102", "cam402": "sub402", "cam502": "sub502"}
SEGMENTS = ["00", "01"]


def final(paths):
    """True if no segment changes size over 5 s and a later segment exists."""
    before = [p.stat().st_size for p in paths]
    time.sleep(5)
    nxt = paths[-1].with_name(paths[-1].name.replace(f"_{SEGMENTS[-1]}", "_02"))
    return nxt.is_file() and before == [p.stat().st_size for p in paths]


def main():
    (OUT / "src").mkdir(parents=True, exist_ok=True)
    names = {}
    for alias, stem in CAMS.items():
        parts = [REC / f"{stem}_{s}.mkv" for s in SEGMENTS]
        if not final(parts):
            raise SystemExit(f"{alias}: recording segments still growing")
        lst = OUT / "src" / f"{alias}.txt"
        lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts))
        out = OUT / "src" / f"{alias}.mkv"
        subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                        "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                        str(out)], check=True)
        names[alias] = f"w2h/src/{alias}.mkv"
        print(alias, out.stat().st_size, "bytes")
    (OUT / "sources.local.json").write_text(json.dumps(names, indent=1))


if __name__ == "__main__":
    main()
