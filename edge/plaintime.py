"""Input timestamps of the plain one-ffmpeg path (plainproc.plain_cmd): regenerated.

Cause of pilot v1's live drops (results/pilot/live.txt: 3 ffmpeg drop_frames on each of
the 4 main streams in 10 min): the NVR stamps its 25-fps streams slightly FAST. Its
recordings (data/camera/pilot/main*_0N.mkv, stream copy, 1-ms time base) step 40 ms
apart with ~180 steps of 39 ms and ~8 of 41 ms per 15000 frames, so 15000 frames span
599.83 s, not 600 s (mean step 39.989 ms, +0.03 %). The segment muxer makes ffmpeg's
output constant-rate at the nominal 25 fps (encoder side `-r fps`), so the stamps gain
one output slot every ~3500 frames (~140 s) and ffmpeg then DROPS a decoded frame
(drop_frames). edge.offline's passthrough decoder sees the same collisions as
"non monotonically increasing dts" at frames 1808, 5298, 8787, 12276 of a 10-min
segment (data/pilot/dev/encode_a.txt) but drops nothing there.
Fix: `-r fps` also as an INPUT option. ffmpeg then ignores the stored timestamps and
stamps decoded frame i at i / fps, so the constant-rate output takes every decoded
frame exactly once, in order: nothing dropped, nothing duplicated.
Unchanged: which frames are decoded and in what order; reading speed (-re paces a
file by its packets' own timestamps, a live camera arrives at its own pace); the
encoder side (same -r, time base and NVENC arguments). Same bytes for the same frames:
60 s of main101_01 coded by one ffmpeg with input -r, without it, and with
-fps_mode passthrough gave md5-identical HEVC (2026-12-02); on the 10-min replay the
coded frames are identical up to v1's first drop (results/pilot2/replay.txt).
Why not passthrough of the camera's stamps (also byte-neutral, also drop-free):
SourceClock and segments.py map media time to frame i as i / fps; with the NVR's fast
stamps media time would fall 0.03 % behind the frame count (0.2 s per 10 min, 26 s a
day) and inflate close->written. Regenerated, media time = frames / fps exactly.
Given up: a frame that never arrived is no longer filled in by a duplicate (dup_frames
stays 0), and media time follows the frame count, not the camera's clock (sidecars
keep the wall clock in unix_s). A source sending fewer frames than it probes as (the
NVR sub-streams: 25 fps probed, ~20 sent; edge/README.md) now shows a growing input lag
(E1 `valid` false) instead of ~20 % duplicate frames.
"""


def regen_input_ts(dec_head, fps):
    """The decoder side with `-r fps` placed right before its (last) `-i`."""
    i = len(dec_head) - 1 - dec_head[::-1].index("-i")
    return dec_head[:i] + ["-r", f"{fps}"] + dec_head[i:]


def encoder_fps(enc_cmd):
    """The `-r` of the raw-pipe encoder command (encode.encoder_cmd), as written there."""
    return enc_cmd[enc_cmd.index("-r") + 1]
