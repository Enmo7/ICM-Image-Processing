"""One encoder process for several qualities of the same picture (edge.offline --multi).

Why: offline, the slow part is the Python side (read a 6-12 MB frame, smooth it on the
GPU, write it to a pipe), ~45 fps alone and ~10 fps per process when 11 such processes
share this machine (2026-11-30). The roi arm feeds the SAME smoothed frame to all its
CQs, so it is piped once into one ffmpeg that `split`s it to one hevc_nvenc per CQ:
the Python work per frame is paid once instead of once per CQ.
Same streams: after the split each output gets exactly the encoder arguments of the
one-encoder path (edge/offline_cli.codec_args, which also asks for yuv420p, so each
branch converts BGR -> yuv420p with the same swscale defaults). Checked: md5-identical
to the one-encoder files on pub_bkk11 (results/w2/checks.txt).
NVENC sessions: one per output (the card refused an 11th concurrent session).
"""
from edge.ingest import FFMPEG


def multi_encoder_cmd(width, height, fps, outputs):
    """ffmpeg: raw BGR on stdin -> one elementary .hevc per (codec_args, path)."""
    k = len(outputs)
    labels = "".join(f"[o{i}]" for i in range(k))
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
           "-r", f"{fps}", "-i", "pipe:0",
           "-filter_complex", f"[0:v]split={k}{labels}" if k > 1 else "[0:v]null[o0]"]
    for i, (args, path) in enumerate(outputs):
        cmd += ["-map", f"[o{i}]", *args, "-f", "hevc", str(path)]
    return cmd
