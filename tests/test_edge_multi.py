"""edge multi-stream pieces: shared batched detector, seek/pipe helpers, CLI sources,
unique ids. Synthetic arrays and fake objects only (no GPU, no video)."""
import json

import numpy as np
import pytest

from edge.batchdetect import SharedDetector
from edge.multi_cli import parse, sources, unique
from edge.streamio import redact, resume_cmd, write_all


def frames(*sizes):
    return [np.zeros((h, w, 3), np.uint8) for w, h in sizes]


def test_one_batch_serves_every_stream_and_fails_open():
    seen = []

    def predict(batch):
        seen.append([f.shape for f in batch])
        return [[(1, 2, 3, 4, 0.9)] for _ in batch]
    det = SharedDetector(None, predict=predict)
    a, b = det.add_stream("a"), det.add_stream("b")
    assert a.boxes_for(0, 10) is None                      # no detection yet -> sharp
    for i, f in enumerate(frames((8, 6), (8, 6), (4, 2))):
        a.offer(i, f) if i < 2 else b.offer(7, f)          # a: newest frame wins
    assert det.tick() == 2 and seen == [[(6, 8, 3), (2, 4, 3)]]
    assert a.log == [(1, [(1, 2, 3, 4, 0.9)])] and b.latest[0] == 7
    assert a.boxes_for(5, 10) and a.boxes_for(12, 10) is None   # stale -> sharp
    assert det.tick() == 0                                 # nothing new: no call
    det.predict = lambda batch: 1 / 0                      # e.g. CUDA OOM
    a.offer(20, frames((8, 6))[0])
    det.tick()
    assert a.latest is None and a.errors[0][1].startswith("ZeroDivisionError")
    assert b.latest is not None                            # not in that batch


def test_resume_cmd_seeks_files_only(tmp_path, monkeypatch):
    import edge.loopinput as li          # no ffmpeg here: the remux only renames
    monkeypatch.setattr(li, "remux", lambda p: str(p).replace(".ffconcat", ".mkv"))
    lst = tmp_path / "in.ffconcat"
    make = resume_cmd("F:/clip.mp4", True, True, 25.0, 10.0, list_path=lst)
    assert "-ss" not in make(0) and "concat" not in make(0)
    cmd = make(300)                       # 12 s into a 10-s loop -> rotated copy at 2 s
    assert "-ss" not in cmd and cmd[cmd.index("-i") + 1] == str(tmp_path / "in.mkv")
    assert cmd.index("-stream_loop") < cmd.index("-i") and "concat" not in cmd
    assert "inpoint 2.000" in lst.read_text() and "outpoint 2.000" in lst.read_text()
    once = resume_cmd("F:/clip.mp4", True, False, 25.0, 10.0)(50)    # no loop: exact -ss
    assert once[once.index("-ss") + 1] == "2.000" and once.index("-ss") < once.index("-i")
    with pytest.raises(ValueError):       # looped + part-way needs the list (no -ss loop)
        resume_cmd("F:/clip.mp4", True, True, 25.0, 10.0)(300)
    assert "-ss" not in resume_cmd("rtsp://h/x", True, False, 25.0, None)(300)
    off = resume_cmd("F:/clip.mp4", True, True, 25.0, 10.0, start_s=7.0, list_path=lst)
    off(100)                                               # 7 + 4 s, wrapped
    assert "inpoint 1.000" in lst.read_text()
    assert "-ss" not in resume_cmd("rtsp://h/x", True, False, 25.0, None, start_s=5)(0)


def test_redact_keeps_alias_never_file_name():
    src = r"F:\data\Device_X_{GUID}.avi"
    got = redact(f"{src}: Invalid data; F:/data/Device_X_{{GUID}}.avi", src, "hik_a")
    assert "GUID" not in got and got.count("<hik_a>") == 2
    assert redact("rtsp://u:pw@h/x lost", "rtsp://u:pw@h/x", "cam") == "rtsp://***@h/x lost"


def test_write_all_survives_short_writes():
    got = bytearray()

    class Pipe:
        def write(self, mv):
            got.extend(bytes(mv[:5]))
            return min(5, len(mv))
    f = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    write_all(Pipe(), f)
    assert bytes(got) == f.tobytes()


def test_sources_use_aliases_and_refuse_unknown(tmp_path):
    table = tmp_path / "w2.json"
    table.write_text(json.dumps({"_note": "x", "cam_a": "a b.avi"}))
    a = parse(["--alias", "cam_a", "--files", "x.mp4"])
    got = sources(a, table)
    assert got == [("s0", "x.mp4"), ("cam_a", str(tmp_path / "a b.avi"))]
    with pytest.raises(SystemExit):
        sources(parse(["--alias", "_note"]), table)
    with pytest.raises(SystemExit):
        sources(parse([]), table)


def test_unique_ids():
    got = unique([("hik", "a"), ("hik", "a"), ("pub", "b"), ("hik", "c")])
    assert [x[0] for x in got] == ["hik", "hik_2", "pub", "hik_3"]
