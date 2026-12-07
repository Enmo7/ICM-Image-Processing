"""edge.files_cli: folder expansion and the encoder command (no GPU needed)."""
from pathlib import Path

from edge.files_cli import encode_cmd, inputs


def test_inputs_expands_folders_and_keeps_files(tmp_path):
    (tmp_path / "b.mp4").write_bytes(b"x")
    (tmp_path / "a.MKV").write_bytes(b"x")
    (tmp_path / "notes.txt").write_bytes(b"x")
    single = tmp_path / "c.avi"
    assert inputs([tmp_path]) == [tmp_path / "a.MKV", tmp_path / "b.mp4"]
    assert inputs([single]) == [single]


def test_encode_cmd_uses_engine_settings():
    cmd = encode_cmd(Path("in.mp4"), Path("out.mp4"), 38, 10, 25.0)
    assert cmd[cmd.index("-c:v") + 1] == "hevc_nvenc"
    assert cmd[cmd.index("-cq") + 1] == "38"
    assert cmd[cmd.index("-g") + 1] == "250"          # 10 s at 25 fps
    assert "-an" in cmd and cmd[-1] == "out.mp4"
