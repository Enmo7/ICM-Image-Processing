"""Pieces added for the week-2 timing runs (rules/video_w2.yaml realtime_e1_week2):
NVR channel URLs built from the one stored URL, the plain profile's do-nothing
detector, the one-ffmpeg command / clock / segment offset, the screen's verdict (clip
cut: test_edge_clipcut.py). Fake data only (no GPU, no video, no real camera URL)."""
import argparse
import sys
from pathlib import Path

import pytest

from edge.camera import channel_url
from edge.multi_sources import sources
from edge.nodetect import NoDetector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "w2"))
from e1_screen import argv_for, verdict  # noqa: E402


def test_channel_url_swaps_only_the_channel(tmp_path):
    env = tmp_path / "cam.env"
    env.write_text("ICM_CAMERA_URL=rtsp://u:p@w@10.0.0.9:554/Streaming/Channels/501\n")
    assert channel_url("102", env) == "rtsp://u:p@w@10.0.0.9:554/Streaming/Channels/102"
    env.write_text("ICM_CAMERA_URL=rtsp://u:secret@10.0.0.9/live\n")
    with pytest.raises(ValueError) as e:
        channel_url(102, env)
    assert "secret" not in str(e.value)     # the error is masked


def test_sources_cams_get_channel_ids(monkeypatch):
    monkeypatch.setattr("edge.multi_sources.channel_url", lambda c: f"rtsp://x/{c}")
    a = argparse.Namespace(files=None, alias=None, urls=None, camera=False,
                           cams=["102", "202"])
    assert sources(a) == [("cam102", "rtsp://x/102"), ("cam202", "rtsp://x/202")]


def test_no_detector_never_gives_boxes():
    det = NoDetector()
    v = det.add_stream("a")
    v.offer(0, object())
    assert v.take() is None and v.boxes_for(0, 10) is None
    assert det.predict([1, 2]) == [[], []] and det.batch_ms == [] and det.overruns == 0
    det.start(), det.stop(), det.join(1)


def test_screen_args_and_verdict():
    got = argv_for("plain", "hik", 4, 120, True)
    assert got[got.index("--alias") + 1:got.index("--loop")] == [
        "hik_sos1", "hik_sos2", "hik_exit", "hik_sos1"]
    assert "--no-roi" in got and "--nvdec" not in got and "--plain-relay" not in got
    assert "--plain-relay" in argv_for("relay", "hik", 1, 60, True)
    assert {"--nvdec"} <= set(argv_for("roi", "1080", 1, 120, False)) - {"--no-roi"}
    e1 = {"valid": True, "zero_drops": True, "p95_close_ok": True, "cpu_ok": True,
          "vram_ok": False}
    assert verdict({"e1": e1}) == (True, False)        # over the cap, still real time
    assert verdict({"e1": {**e1, "zero_drops": False}}) == (False, False)


def test_plain_cmd_joins_decoder_and_encoder_sides():
    from edge.plainproc import plain_cmd
    dec = ["ff", "-nostdin", "-re", "-i", "in.mp4", "-an", "-f", "rawvideo", "pipe:1"]
    enc = ["ff", "-f", "rawvideo", "-r", "25", "-i", "pipe:0", "-c:v", "hevc_nvenc", "-f",
           "segment", "-segment_list", "pipe:1", "seg_%05d.mkv"]
    got = plain_cmd(dec, enc, 7)                       # input stamps regenerated at -r 25
    assert got[:7] == ["ff", "-re", "-r", "25", "-i", "in.mp4", "-an"] and "-nostdin" not in got
    assert "rawvideo" not in got and "pipe:0" not in got and got[-1] == "seg_%05d.mkv"
    assert got[got.index("-segment_start_number") + 1] == "7"
    assert got.index("-progress") < got.index("-c:v") and "-vf" not in got   # same encode


def test_source_clock_and_progress_lines():
    import io
    from edge.plainproc import Progress, SourceClock
    c = SourceClock(25.0)
    assert len(c) == 0 and c.lag_s() is None
    c.seen(25, 101.0)                 # frame 25 at 101 s -> start <= 100 s
    c.seen(50, 102.5)                 # 0.5 s late: t0 stays 100, lag 0.5
    assert c.t0 == 100.0 and c[50] == 102.0 and abs(c.lag_s() - 0.5) < 1e-9
    clock, hits = SourceClock(10.0), []
    text = (b"frame=0\nfps=0.0\nframe=5\ndrop_frames=2\ndup_frames=3\nout_time_us=1\n"
            b"rtsp://u:pw@h/x: Connection refused\n")      # ffmpeg drops / dups are kept
    p = Progress(io.BytesIO(text), clock, lambda: hits.append(1))
    p.run()
    assert clock.frames == 5 and hits == [1] and "pw" not in p.errors
    assert clock.ff == {"drop_frames": 2, "dup_frames": 3}
    assert "Connection refused" in p.errors and "fps=" not in p.errors


def test_plain_watcher_removes_the_live_start_offset(tmp_path):
    import io
    from edge.plainproc import PlainWatcher, SourceClock
    clock = SourceClock(25.0)
    clock.seen(25, 101.0)                                 # t0 = 100 s
    for n in ("seg_00000.mkv", "seg_00001.mkv"):
        (tmp_path / n).write_bytes(b"x")
    w = PlainWatcher(io.BytesIO(b"seg_00000.mkv,0.0,3.08\nseg_00001.mkv,3.08,5.08\n"),
                     tmp_path, 25.0, {}, clock, [], None, None, seg_s=2.0)
    w.run()
    assert w.offset == 1.08 and [s["end_s"] for s in w.segments] == [2.0, 4.0]
    assert w.segments[1]["start_s"] == 2.0
