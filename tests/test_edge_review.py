"""edge/ review fixes: probe never leaks the URL, rate = tbr, detector fails open,
Matroska segments, wall-clock sidecars, concat list. Synthetic data only; no GPU,
no ffmpeg run, no YOLO weights (the model class is replaced by a stub)."""
import json
import subprocess
import time
import traceback

import numpy as np
import pytest

import edge.detect as detect
import edge.ingest as ingest
from edge.encode import encoder_cmd
from edge.segments import SegmentWatcher

SECRET = "rtsp://admin:S3cr@t@10.0.0.9:554/Streaming/Channels/501"


def test_probe_timeout_error_hides_password(monkeypatch):
    def hang(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))
    monkeypatch.setattr(ingest.subprocess, "run", hang)
    with pytest.raises(RuntimeError) as e:
        ingest.probe(SECRET, timeout=1)
    text = "".join(traceback.format_exception(e.value))    # what a crash would print
    assert "S3cr" not in text and "admin" not in text and "***@10.0.0.9" in text


def test_parse_stream_prefers_tbr_and_handles_missing_fps():
    clip = ("Stream #0:0[0x1](und): Video: h264 (Baseline) (avc1 / 0x31637661), "
            "yuv420p(tv), 1024x576, 905 kb/s, 29.97 fps, 30 tbr, 600 tbn\n")
    assert ingest.parse_stream(clip) == (1024, 576, 30.0)
    cam = "Stream #0:0: Video: hevc (Main), yuvj420p(pc), 2560x1440, 25 tbr, 90k tbn\n"
    assert ingest.parse_stream(cam) == (2560, 1440, 25.0)
    assert ingest.parse_stream("no video here") is None


class _Stub:
    def __init__(self, *a):
        pass


def _detector(monkeypatch, result):
    monkeypatch.setattr(detect, "YOLO", _Stub)
    d = detect.Detector("w.pt", every=15)
    d.detect = result
    return d


def _run_once(d, index):
    d.start()
    d.offer(index, np.zeros((4, 4, 3), np.uint8))
    for _ in range(200):                       # wait for the thread to consume it
        if d.log or d.errors:
            break
        time.sleep(0.01)
    d.stop()
    d.join(2)


def test_detector_boxes_and_staleness(monkeypatch):
    d = _detector(monkeypatch, lambda f: [(1.0, 2.0, 3.0, 4.0, 0.9)])
    assert d.boxes_for(0, 60) is None          # nothing detected yet -> unknown
    _run_once(d, 30)
    assert d.boxes_for(45, 60) == [(1.0, 2.0, 3.0, 4.0, 0.9)]
    assert d.boxes_for(91, 60) is None         # older than max_age -> unknown


def test_detector_failure_fails_open_and_is_recorded(monkeypatch):
    def boom(frame):
        raise RuntimeError("CUDA out of memory")
    d = _detector(monkeypatch, boom)
    d.latest = (0, [(0, 0, 1, 1, 0.5)])        # an older good detection
    _run_once(d, 15)
    assert d.boxes_for(16, 60) is None and d.errors[0][0] == 15
    assert "out of memory" in d.errors[0][1]


def test_encoder_writes_matroska_segments_by_default(tmp_path):
    cmd = encoder_cmd(64, 32, 30, tmp_path, cq=30)
    assert cmd[cmd.index("-segment_format") + 1] == "matroska"
    assert cmd[-1].endswith("seg_%05d.mkv")
    ts = encoder_cmd(64, 32, 30, tmp_path, fmt="mpegts")
    assert ts[-1].endswith("seg_%05d.ts")


def test_sidecar_carries_wall_clock(tmp_path):
    (tmp_path / "seg_00000.mkv").write_bytes(b"x" * 10)
    pushed = [100.0 + i / 30 for i in range(60)]
    w = SegmentWatcher(None, tmp_path, 30, {}, pushed, [(0, [(1, 2, 3, 4, 0.9)])])
    w._close("seg_00000.mkv", 0.0, 2.0)
    side = json.loads((tmp_path / "seg_00000.json").read_text())
    assert side["frames"] == [0, 59] and side["bytes"] == 10
    assert side["unix_s"] == [round(w.epoch + pushed[0], 3), round(w.epoch + pushed[59], 3)]
