"""Reference encodes of the SAME replayed input, to price the edge pipeline's bytes.

    .venv/Scripts/python -m edge.baselines --clip CLIP --seconds 180 --out DIR
        --cq 30 --gop-s 10 --x265-crfs 28 32

(a) nvenc_noroi : hevc_nvenc with the live pipeline's exact settings (encode.nvenc_args,
                  same CQ, same 10-s GOP), no smoothing. The difference to the edge run
                  is the ROI alone.
(b) x265_gop1s  : libx265 CRF, 1-s GOP, preset medium, info=0, as in the earlier site-
                  video study (scripts/codecs/video_chunks.py), at one or more CRFs.
Input = the clip looped to `seconds`, exactly as edge.run --loop replays it, passed
through bgr24 first so the colour round trip matches the pipeline's raw-BGR pipe.
Each stream is saved (private, under data/) so agreement.py can decode it.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

from edge.encode import nvenc_args
from edge.ingest import FFMPEG, probe


def encode(clip, seconds, codec_args, path):
    """Encode the looped clip to an elementary HEVC file; (bytes, encode wall s)."""
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-stream_loop", "-1",
           "-i", str(clip), "-t", f"{seconds}", "-an", "-vf", "format=bgr24",
           *codec_args, "-f", "hevc", str(path)]
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    return Path(path).stat().st_size, time.perf_counter() - t0


def x265_args(crf, gop):
    return ["-c:v", "libx265", "-preset", "medium", "-pix_fmt", "yuv420p",
            "-x265-params", f"crf={crf}:keyint={gop}:min-keyint={gop}:scenecut=0:"
            "open-gop=0:info=0:log-level=none"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cq", type=float, default=30)
    ap.add_argument("--gop-s", type=float, default=10)
    ap.add_argument("--x265-crfs", type=int, nargs="*", default=[28, 32])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _, _, fps = probe(a.clip)
    jobs = {f"nvenc_noroi_cq{a.cq:g}": nvenc_args(a.cq, round(fps * a.gop_s))}
    jobs.update({f"x265_gop1s_crf{c}": x265_args(c, round(fps)) for c in a.x265_crfs})
    result = {}
    for name, args in jobs.items():
        size, wall = encode(a.clip, a.seconds, args, out / f"{name}.hevc")
        result[name] = {"bytes": size, "kbit_s": size * 8 / a.seconds / 1000,
                        "encode_wall_s": wall, "file": f"{name}.hevc"}
        print(f"{name:22s} {size:>10d} B  {size * 8 / a.seconds / 1000:8.1f} kbit/s  "
              f"encode {wall:6.1f} s ({a.seconds / wall:.1f}x real time)", flush=True)
    (out / "baselines.json").write_text(json.dumps(
        {"settings": {**vars(a), "fps": fps}, "result": result}, indent=1))


if __name__ == "__main__":
    main()
