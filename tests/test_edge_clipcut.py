"""edge/clipcut.py: loop only a file's first N s through a cached stream-copied cut.
Fake ffmpeg (no video): which sources get a video-only copy, its alias-only name,
one cut shared by copies (_2, _3), an error that never holds the file name, and the
redaction of both paths."""
import argparse
from pathlib import Path

import pytest

import edge.clipcut as cc


@pytest.fixture
def fake(monkeypatch, tmp_path):
    state = argparse.Namespace(calls=[], rc=0)

    def run(cmd, **kw):
        state.calls.append(cmd)
        Path(cmd[-1]).write_bytes(b"cut")           # the .part file ffmpeg would write
        return argparse.Namespace(returncode=state.rc)
    monkeypatch.setattr(cc.subprocess, "run", run)
    return state


def test_looped_files_loop_a_video_only_copy(fake, tmp_path):
    src = "F:/data/Device_X_{GUID}.avi"
    assert cc.clip_source(src, "hik_a", 180, False, tmp_path) == src      # not looped
    assert cc.clip_source("rtsp://u:p@h/x", "cam", 180, True, tmp_path).startswith("rtsp")
    short = cc.clip_source("F:/c.mp4", "pub", 180, True, tmp_path)   # short .mp4: copied
    assert Path(short).name == "pub_first180s.mkv"                     # (video only)
    whole = cc.clip_source("F:/c.mp4", "pub", None, True, tmp_path)    # no limit: no -t
    assert Path(whole).name == "pub_video.mkv" and "-t" not in fake.calls[-1]
    got = cc.clip_source(src, "hik_a", 180, True, tmp_path)
    assert Path(got).name == "hik_a_first180s.mkv" and "GUID" not in got
    assert cc.clip_source(src, "hik_a_2", 180, True, tmp_path) == got    # shared, cached
    cmd = fake.calls[-1]
    assert len(fake.calls) == 3 and cmd[cmd.index("-t") + 1] == "180" and "copy" in cmd
    assert cmd[cmd.index("-map") + 1] == "0:v:0"                       # no audio stream


def test_failed_cut_names_the_alias_only(fake, tmp_path):
    fake.rc = 1
    with pytest.raises(RuntimeError) as e:
        cc.clip_source("F:/data/Device_X_{GUID}.avi", "hik_b", 180, True, tmp_path)
    assert "GUID" not in str(e.value) and "<hik_b>" in str(e.value)


def test_prepare_redacts_both_paths(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(cc, "CUTS", tmp_path)
    monkeypatch.setattr(cc, "clip_source", lambda s, sid, c, lp: str(tmp_path / "cut.mkv"))
    a = argparse.Namespace(clip_s=180, loop=True)
    src, red = cc.prepare("F:/data/Device_X_{GUID}.avi", "hik_c", a)
    text = red(f"{src} and F:/data/Device_X_{{GUID}}.avi")
    assert "GUID" not in text and "cut.mkv" not in text and text.count("<hik_c>") == 2
