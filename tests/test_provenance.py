"""Provenance records: file hashes, package versions, git state, round trip to JSON."""
import json

from icm.provenance import provenance, sha256, write_provenance


def test_sha256_matches_a_known_digest(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert sha256(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_record_has_the_fields_a_reviewer_needs(tmp_path):
    f = tmp_path / "w.pt"
    f.write_bytes(b"weights")
    rec = write_provenance(tmp_path / "p.json", {"imgsz": 1280}, {"weights": f})
    back = json.loads((tmp_path / "p.json").read_text())
    assert back == rec
    for key in ("date", "command", "python", "platform", "git", "packages"):
        assert key in back
    assert back["settings"]["imgsz"] == 1280
    assert back["hashes"]["weights"] == sha256(f)
    assert back["packages"]["numpy"] is not None     # a core dependency is installed


def test_record_without_inputs_is_fine():
    assert provenance()["settings"] == {} and provenance()["hashes"] == {}
