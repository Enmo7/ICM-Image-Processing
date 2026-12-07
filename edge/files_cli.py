"""Compress video FILES you give it, as fast as the GPU allows, with the engine's settings.

    .venv/Scripts/python -m edge.files_cli VIDEO_OR_FOLDER ... [--cq 38] [--out DIR]

Same encoder as the live engine (edge/encode.nvenc_args: hevc_nvenc, constant quality CQ,
keyframe every --gop-s seconds, no B-frames), but on whole files and without real-time
pacing: a 1-min 1080p clip takes a few seconds. Output: one .mp4 per input in --out (sound
dropped, like the engine), and a size table before/after. Folders are searched for video
files (not recursively). Use edge.multi_cli --files instead to test the live path.
"""
import argparse
import subprocess
import time
from pathlib import Path

from edge.encode import nvenc_args
from edge.ingest import FFMPEG, probe

VIDEO = {".mp4", ".mkv", ".avi", ".mov", ".ts", ".m4v", ".webm", ".hevc", ".h264"}


def inputs(paths):
    """Files as given; folders expanded to their video files, sorted."""
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(f for f in p.iterdir() if f.suffix.lower() in VIDEO)
        else:
            out.append(p)
    return out


def encode_cmd(src, dst, cq, gop_s, fps):
    """ffmpeg: decode src, encode with the engine's NVENC settings, video only, to dst."""
    gop = max(1, round(fps * gop_s))
    return [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(src),
            "-an", "-sn", *nvenc_args(cq, gop), str(dst)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", help="video files and/or folders")
    ap.add_argument("--cq", type=float, default=38, help="higher = smaller, less detail")
    ap.add_argument("--gop-s", type=float, default=10, help="seconds between keyframes")
    ap.add_argument("--out", default="data/compressed")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    total_in = total_out = 0
    print(f"{'file':40s} {'before MB':>10s} {'after MB':>9s} {'ratio':>6s} {'time s':>7s}")
    for src in inputs(a.paths):
        dst = out / f"{src.stem}_cq{a.cq:g}.mp4"
        t0 = time.perf_counter()
        try:
            _, _, fps = probe(src)
            subprocess.run(encode_cmd(src, dst, a.cq, a.gop_s, fps), check=True,
                           capture_output=True, text=True)
        except (RuntimeError, subprocess.CalledProcessError) as e:
            print(f"{src.name:40s} FAILED: {str(getattr(e, 'stderr', '') or e)[-200:]}")
            continue
        b_in, b_out = src.stat().st_size, dst.stat().st_size
        total_in, total_out = total_in + b_in, total_out + b_out
        print(f"{src.name[:40]:40s} {b_in / 1e6:10.1f} {b_out / 1e6:9.1f} "
              f"{b_out / b_in:6.3f} {time.perf_counter() - t0:7.1f}")
    if total_in:
        print(f"{'total':40s} {total_in / 1e6:10.1f} {total_out / 1e6:9.1f} "
              f"{total_out / total_in:6.3f}   -> {out}")


if __name__ == "__main__":
    main()
