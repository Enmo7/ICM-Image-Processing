"""Encode: hardware HEVC (hevc_nvenc), long GOP, constant quality, in short segments.

Choices and why:
- hevc_nvenc: the CPU stays free and one encoder handles many streams; libx265 at
  `medium` needed ~0.4 s per frame here (memory note x265-roi-findings), far too slow.
- GOP 10 s (keyframe every 10 s, no scene-cut keyframes): the camera is static, and
  the plan's step-0 found intra frames take a large share of the bytes at a 1-s GOP.
- Constant quality (-rc vbr -cq Q -b:v 0): bytes follow content, so a smoothed
  background shows up directly as fewer bytes; a bitrate target would hide it.
- Segments of `seg_s` seconds, split at ANY frame (break_non_keyframes): short files
  keep close->written latency low without shortening the GOP. They form one continuous
  stream; a player joining mid-way waits for the next keyframe (at most 10 s).
- Container: Matroska by default, not MPEG-TS. Remuxing the same HEVC payload into 2-s
  segments (review, 2026-11-30) cost +15.1 % (CQ 30) / +36.9 % (CQ 38) bytes as
  MPEG-TS (188-byte packets, padding per frame, PAT/PMT every 0.1 s) but only +0.9 % /
  +2.5 % as Matroska (MP4 +1.0 % / +2.8 %). A closed .mkv is complete and valid;
  --seg-format mpegts stays available for HLS-style players.
- The segment list goes to stdout as CSV ("file,start,end"): ffmpeg prints a line only
  after the segment file is closed, which is what segments.py timestamps.
"""
import subprocess

from edge.ingest import FFMPEG


def nvenc_args(cq, gop, preset="p5"):
    """Encoder arguments shared by the live pipeline and the no-ROI baseline."""
    return ["-c:v", "hevc_nvenc", "-preset", preset, "-tune", "hq", "-rc", "vbr",
            "-cq", f"{cq}", "-b:v", "0", "-g", f"{gop}", "-keyint_min", f"{gop}",
            "-no-scenecut", "1", "-bf", "0", "-pix_fmt", "yuv420p"]


EXT = {"matroska": "mkv", "mpegts": "ts"}


def encoder_cmd(width, height, fps, out_dir, cq=30, gop_s=10, seg_s=2, fmt="matroska",
                pix_fmt="bgr24"):
    """ffmpeg reading raw frames (BGR, or yuv420p: no conversion) on stdin and writing
    out_dir/seg_%05d.<ext>."""
    gop = max(1, round(fps * gop_s))
    return [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "rawvideo", "-pix_fmt", pix_fmt, "-s", f"{width}x{height}",
            "-r", f"{fps}", "-i", "pipe:0", *nvenc_args(cq, gop),
            "-f", "segment", "-segment_format", fmt, "-segment_time", f"{seg_s}",
            "-break_non_keyframes", "1", "-segment_list", "pipe:1",
            "-segment_list_type", "csv", str(out_dir / f"seg_%05d.{EXT[fmt]}")]


def start_encoder(cmd, log_path):
    """Popen with stdin for frames, stdout for the segment list, stderr to a file.

    stderr goes to a file, not a pipe: nobody reads it during the run, and an unread
    pipe would eventually stall the encoder."""
    log = open(log_path, "wb")
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=log, bufsize=0), log
