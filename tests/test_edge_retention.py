"""edge.retention: which finished segments go, and that nothing else is ever touched."""
import os

from edge.multi_cli import parse
from edge.retention import finished, plan, prune, start

NOW = 1_000_000.0
H = 3600


def make(root, stream, n, t, size=1000, sidecar=True, ext="mkv"):
    """seg_<n>.<ext> (+ .json) in root/stream with file time t; returns the video path."""
    d = root / stream
    d.mkdir(parents=True, exist_ok=True)
    v = d / f"seg_{n:05d}.{ext}"
    v.write_bytes(b"x" * size)
    os.utime(v, (t, t))
    if sidecar:
        (d / f"seg_{n:05d}.json").write_text("{}")
    return v


def test_age_rule_keeps_newest_per_stream(tmp_path):
    old = [make(tmp_path, "cam101", i, NOW - (100 - i) * H) for i in range(3)]
    stale = make(tmp_path, "cam201", 0, NOW - 99 * H)          # only segment of a stream
    fresh = make(tmp_path, "cam101", 9, NOW - 1 * H)
    gone = [s[2] for s in plan(finished(tmp_path), NOW, keep_hours=72)]
    assert sorted(gone) == sorted(old)
    assert stale not in gone and fresh not in gone            # newest of each stream stays


def test_size_rule_oldest_first(tmp_path):
    vs = [make(tmp_path, "cam101", i, NOW - (10 - i) * 60, size=10**6) for i in range(5)]
    gone = [s[2] for s in plan(finished(tmp_path), NOW, max_gb=0.0025)]
    assert gone == vs[:3]                                     # 5 x 1 MB -> 2 MB left


def test_prune_deletes_pairs_and_nothing_else(tmp_path):
    a = make(tmp_path, "cam101", 0, NOW - 80 * H)
    b = make(tmp_path, "cam101", 1, NOW - 79 * H, ext="ts")
    writing = make(tmp_path, "cam101", 2, NOW - 90 * H, sidecar=False)   # still open
    last = make(tmp_path, "cam101", 3, NOW - 78 * H)
    other = tmp_path / "cam101" / "seg_notes.mkv"
    other.write_text("not a segment")
    os.utime(other, (NOW - 99 * H, NOW - 99 * H))
    (tmp_path / "run.json").write_text("{}")
    n, freed = prune(tmp_path, keep_hours=72, now=NOW)
    assert n == 2 and freed > 0
    for v in (a, b):
        assert not v.exists() and not v.with_suffix(".json").exists()
    assert writing.exists() and last.exists() and other.exists()
    assert (tmp_path / "run.json").exists()


def test_dry_run_deletes_nothing(tmp_path, capsys):
    v = make(tmp_path, "cam101", 0, NOW - 80 * H)
    make(tmp_path, "cam101", 1, NOW)
    assert prune(tmp_path, keep_hours=72, dry_run=True, now=NOW)[0] == 1
    assert v.exists() and "would delete" in capsys.readouterr().out


def test_missing_root_and_no_rules(tmp_path):
    assert prune(tmp_path / "not_yet", keep_hours=1) == (0, 0)  # run folder not made yet
    make(tmp_path, "cam101", 0, NOW - 999 * H)
    make(tmp_path, "cam101", 1, NOW)
    assert plan(finished(tmp_path), NOW) == []                 # no rule -> keep all
    assert not start(tmp_path).is_set()                        # no thread without a rule


def test_multi_cli_flags():
    a = parse(["--no-roi", "--files", "x.mkv", "--keep-hours", "72", "--max-gb", "100"])
    assert (a.keep_hours, a.max_gb) == (72.0, 100.0)
    a = parse(["--no-roi", "--files", "x.mkv"])
    assert a.keep_hours is None and a.max_gb is None
