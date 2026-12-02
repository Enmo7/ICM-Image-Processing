"""Pilot, camera side: the camera's own HEVC payload over exactly the frames we coded,
and its native keyframe interval and bitrate (rules/pilot_v1.yaml "Bytes", report_only).

    W2_SET=pilot PILOT_SPLIT=dev .venv/Scripts/python scripts/w2/pilot_camera.py

Per video (one recorded 10-min segment): the recording is remuxed by stream copy to an
elementary Annex-B stream (-c copy -f hevc: ffmpeg inserts hevc_mp4toannexb, start codes
and in-band parameter sets, the same framing as our hevc_nvenc .hevc files), then
packets.py's framecrc call gives every access unit's size and keyframe flag. Asserted:
the sizes add up to the file, and the packet count equals the frames our encoder coded
(job log source_frames; edge.offline decodes every frame, -fps_mode passthrough), so
camera frame n is our frame n. The temporary .hevc is deleted after it is measured.
Output: data/pilot/<split>/camera_packets.json (sizes + key flags, numbers only, kept
local with the rest of the split) and results/pilot/<split>/camera_rates.json.
"""
import json
import subprocess
import statistics

from packets import FFMPEG
from pilot_bytes import key_gaps, parse_packets
from sources import ALIASES, DATA, ENC, PILOT, RESULTS, source_path


def packets_of(alias):
    """[(size, key)] of the camera's elementary stream of one video (temp file)."""
    tmp = DATA / f"camera_{alias}.tmp.hevc"
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                    "-i", str(source_path(alias)), "-map", "0:v:0", "-c", "copy",
                    "-f", "hevc", str(tmp)], check=True)
    text = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin",
                           "-f", "hevc", "-i", str(tmp), "-map", "0:v:0", "-c", "copy",
                           "-f", "framecrc", "-"], capture_output=True, text=True,
                          check=True).stdout
    pk = parse_packets(text)
    assert sum(s for s, _ in pk) == tmp.stat().st_size, f"{alias}: packets != file"
    tmp.unlink()
    return pk


def main():
    if not PILOT:
        raise SystemExit("run with W2_SET=pilot PILOT_SPLIT=dev|test")
    packets, rates = {}, {}
    for alias in ALIASES:
        logs = [json.loads(p.read_text()) for p in (ENC / alias).glob("job_*.json")]
        n = {s["source_frames"] for s in logs}
        fps = {s["fps"] for s in logs}
        assert len(n) == 1 and len(fps) == 1, f"{alias}: job logs disagree {n} {fps}"
        n, fps = n.pop(), fps.pop()
        pk = packets_of(alias)
        assert len(pk) == n, f"{alias}: camera {len(pk)} packets, we coded {n} frames"
        sizes, keys = [s for s, _ in pk], [k for _, k in pk]
        gaps = key_gaps(keys)
        packets[alias] = {"fps": fps, "sizes": sizes, "keys": keys}
        rates[alias] = {"frames": n, "fps": fps, "bytes": sum(sizes),
                        "kbit_s": sum(sizes) * 8 / (n / fps) / 1000,
                        "first_is_key": keys[0], "keyframes": sum(keys),
                        "key_interval_frames": {"median": statistics.median(gaps),
                                                "min": min(gaps), "max": max(gaps)}}
        print(alias, rates[alias], flush=True)
    (DATA / "camera_packets.json").write_text(json.dumps(packets))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "camera_rates.json").write_text(json.dumps(
        {"method": "recording remuxed -c copy -f hevc (Annex-B elementary stream), "
                   "framecrc packet sizes; frames = the frames our encoder coded",
         "videos": rates}, indent=1))


if __name__ == "__main__":
    main()
