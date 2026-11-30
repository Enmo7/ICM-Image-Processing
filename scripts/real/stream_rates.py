"""Whole-stream bitrate and keyframe share of video codec runs, from their extras.json.

    python scripts/real/stream_rates.py --manifest data/real/manifest.json
        --results results/real --codecs A B [--fps 30]

Why: the curves charge each sampled frame the average of its GOP, which is the right
pairing for detector scores. A camera link sees something simpler: total bytes over
total time. video_job.py records every GOP's byte count, keyframe bytes and frame count
next to each sampled frame, so this sums each coded GOP once (frames of one GOP share
it) and prints kbit/s at the nominal 30 fps, the pooled keyframe share, and the ratio
of every codec to the first one at the same CRF.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codecs"))
from video_chunks import chunk_index                      # noqa: E402


def totals(results, codec, setting, rows):
    """(bytes, keyframe bytes, frames) over every distinct GOP of one setting."""
    folder = Path(results) / codec / setting
    gop = json.loads((folder / "provenance.json").read_text())["settings"]["gop"]
    extras = json.loads((folder / "extras.json").read_text())
    seen = {}
    for r in rows:
        e = extras[str(r["id"])]
        seen[r["video"], chunk_index(r["frame"], gop)] = (
            e["chunk_bytes"], e["key_bytes"], e["chunk_frames"])
    return [sum(v[i] for v in seen.values()) for i in range(3)]


def main():
    ap = argparse.ArgumentParser()
    for name in ("--manifest", "--results"):
        ap.add_argument(name, required=True)
    ap.add_argument("--codecs", nargs="+", required=True, help="first = reference")
    ap.add_argument("--fps", type=float, default=30.0)
    a = ap.parse_args()
    rows = json.loads(Path(a.manifest).read_text())
    settings = sorted(p.name for p in (Path(a.results) / a.codecs[0]).iterdir()
                      if (p / "extras.json").is_file())
    print("setting  codec  kbit/s  keyframe_share  frames  ratio_to_first")
    for s in settings:
        first = None
        for codec in a.codecs:
            b, k, n = totals(a.results, codec, s, rows)
            kbps = b * 8 / n * a.fps / 1000
            first = first or kbps
            print(f"{s}  {codec}  {kbps:8.1f}  {k / b:.3f}  {n}  {kbps / first:.3f}")


if __name__ == "__main__":
    main()
