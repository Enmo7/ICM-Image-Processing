"""Weights integrity (icm/weights.py): the manifest decides what may be loaded.

Synthetic files stand in for checkpoints: the check is on bytes, not on what they hold.
"""
import hashlib

import pytest

from icm.weights import WeightsError, read_manifest, verified, verified_bytes


def folder_with(tmp_path, content=b"weights", listed=None, name="m_q1.pth"):
    """A weights folder holding one file and a SHA256SUMS line for `listed` bytes."""
    (tmp_path / name).write_bytes(content)
    if listed is not None:
        hexsum = hashlib.sha256(listed).hexdigest()
        (tmp_path / "SHA256SUMS").write_text(f"{hexsum}  {name}\n")
    return tmp_path / name


def test_matching_file_is_accepted(tmp_path):
    path = folder_with(tmp_path, listed=b"weights")
    assert verified(path) == path
    assert verified_bytes(path) == b"weights"           # load() uses these very bytes
    assert read_manifest(tmp_path) == {"m_q1.pth": hashlib.sha256(b"weights").hexdigest()}


def test_swapped_file_is_refused(tmp_path):
    path = folder_with(tmp_path, content=b"tampered", listed=b"weights")
    with pytest.raises(WeightsError, match="does not match"):
        verified(path)


def test_missing_manifest_or_line_is_refused(tmp_path):
    path = folder_with(tmp_path)                                   # no manifest
    with pytest.raises(WeightsError, match="missing"):
        verified(path)
    folder_with(tmp_path, listed=b"weights", name="other.pth")    # manifest, no line
    with pytest.raises(WeightsError, match="not listed"):
        verified(path)


def test_binary_mode_star_is_understood(tmp_path):
    """`sha256sum -b` writes '<hex> *<name>'; both forms name the same file."""
    path = folder_with(tmp_path)
    (tmp_path / "SHA256SUMS").write_text(
        f"{hashlib.sha256(b'weights').hexdigest()} *m_q1.pth\n")
    assert verified(path) == path


def test_real_manifest_matches_the_exported_weights():
    """The local release: every exported checkpoint matches its line (skipped without)."""
    from pathlib import Path
    folder = Path("weights/codec")
    if not (folder / "SHA256SUMS").is_file():
        pytest.skip("no exported weights on this machine")
    for name in read_manifest(folder):
        assert verified(folder / name)


def test_malformed_manifest_line_names_nothing(tmp_path):
    path = folder_with(tmp_path)
    (tmp_path / "SHA256SUMS").write_text("garbage" + chr(10))
    with pytest.raises(WeightsError, match="not listed"):
        verified(path)
