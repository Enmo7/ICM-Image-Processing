"""Retention: delete the oldest finished segments so a long run cannot fill the disk.

    .venv/Scripts/python -m edge.retention_cli data/camera/out/site --keep-hours 72 --max-gb 100
    (add --every-min 10 to repeat; or edge.multi_cli ... --keep-hours 72: same, in a thread)

The engine never deletes anything; 4 site cameras at CQ 38-40 fill about 12 GB a day. A
segment is finished only once its JSON sidecar exists (written after the segment closes),
so the one being written is never touched. Oldest first (file time): --keep-hours H drops
finished segments older than H hours; --max-gb G then drops more until they total at most
G GB, never the newest finished segment of a stream. The video goes first, then its
sidecar, so a consumer polling sidecars never meets one whose video is gone for long.
Only files named seg_<digits>.mkv/.ts/.json are removed (no folders, no run.json); a file
open elsewhere (Windows refuses) is retried next round. --dry-run deletes nothing.
"""
import re
import threading
import time
from pathlib import Path

SEG = re.compile(r"^seg_\d+\.(mkv|ts)$")
GB = 1e9


def finished(root):
    """[(time, bytes, video, sidecar, stream folder)] of finished segments, oldest first."""
    out = []
    for v in Path(root).rglob("seg_*"):
        side = v.with_suffix(".json")
        try:
            if SEG.match(v.name) and side.exists():
                st = v.stat()
                out.append((st.st_mtime, st.st_size + side.stat().st_size, v, side, v.parent))
        except OSError:
            continue                                # removed while we looked
    return sorted(out, key=lambda s: (s[0], str(s[2])))


def plan(segs, now, keep_hours=None, max_gb=None):
    """The segments to delete under the two rules (pure: no file access)."""
    keep = {id(s) for s in {s[4]: s for s in segs}.values()}   # newest per stream
    drop = [s for s in segs if id(s) not in keep and keep_hours is not None
            and now - s[0] > keep_hours * 3600]
    if max_gb is not None:
        gone = {id(s) for s in drop}                # sets: a day is ~170k segments
        left = sum(s[1] for s in segs if id(s) not in gone)
        for s in segs:                              # oldest first
            if left <= max_gb * GB:
                break
            if id(s) not in gone and id(s) not in keep:
                drop.append(s)
                left -= s[1]
    return drop


def prune(root, keep_hours=None, max_gb=None, dry_run=False, now=None):
    """Apply the rules once; returns (segments deleted, bytes freed)."""
    todo = plan(finished(root), time.time() if now is None else now, keep_hours, max_gb)
    n = freed = 0
    for _, size, video, side, _ in todo:
        try:
            if dry_run:
                print(f"would delete {video.relative_to(root)} ({size / 1e6:.1f} MB)")
            else:
                video.unlink()                      # video first: a sidecar alone is harmless
                side.unlink(missing_ok=True)
            n, freed = n + 1, freed + size
        except OSError:
            continue                                # open elsewhere: next round
    return n, freed


def start(root, keep_hours=None, max_gb=None, every_s=600):
    """Prune now and then every every_s seconds in a daemon thread; returns a stop Event."""
    stop = threading.Event()

    def loop():
        while not stop.wait(0):
            try:
                prune(root, keep_hours, max_gb)
            except OSError:
                pass                                # disk hiccup: never stop the engine
            stop.wait(every_s)
    if keep_hours is not None or max_gb is not None:
        threading.Thread(target=loop, name="retention", daemon=True).start()
    return stop
