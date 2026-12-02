"""Step 3a: the sampled source frames (1 per second) as PNG, and the manifests.

    .venv/Scripts/python scripts/w2/frames.py              # all videos + manifests
    .venv/Scripts/python scripts/w2/frames.py pub_reus ...  # early: frames of these only

Reference frames = the very arrays the encoder was fed: the same NVDEC decoder command
(edge/offline_io.decoder_cmd) read in Python, frames with n % stride == 0 saved.
Software decoding of the source differs (max 29, mean 0.96 grey levels on pub_bkk11:
another NV12 -> BGR path), so it would not be the encoder's input. The number of
decoded frames is asserted equal to the encoder's count (job logs, all agreeing).
Output (private, data/w2/): frames/<alias>/<alias>_<frame:06d>.png;
manifest.json (all 10 videos) and manifest_hik.json (the 3 Hikvision videos, for the
hardhat judge); rows: id, video, frame, time_s, group, file, width, height, fps,
coded_frames. Ids from 1 (COCO style), the same id in both manifests.
"""
import json
import sys
from pathlib import Path

import cv2

from sampling import expected_samples, group_of, sample_indices
from sources import ALIASES, DATA, ENC, GROUP_S, HIK, cut_seconds, source_path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edge.ingest import probe                                   # noqa: E402
from edge.offline_io import decoder_cmd, read_frames            # noqa: E402


def source_frames(alias):
    """Frames the encoder saw; every job log of the video must agree (asserted)."""
    counts = {json.loads(p.read_text())["source_frames"]
              for p in (ENC / alias).glob("job_*.json")}
    if len(counts) != 1:
        raise RuntimeError(f"{alias}: job logs disagree or missing: {counts}")
    return counts.pop()


def reference(alias, w, h, fps, n):
    """Save the sampled source frames exactly as the encoder received them."""
    folder = DATA / "frames" / alias
    folder.mkdir(parents=True, exist_ok=True)
    want, count = set(sample_indices(n, fps)), 0
    if all((folder / f"{alias}_{i:06d}.png").is_file() for i in want):
        return                                        # done by an earlier run
    for old in folder.glob("*.png"):
        old.unlink()                                  # never mix two extractions
    for i, frame in enumerate(read_frames(decoder_cmd(source_path(alias),
                                                      cut_seconds(alias)), w, h)):
        if i in want:
            cv2.imwrite(str(folder / f"{alias}_{i:06d}.png"), frame)
        count += 1
    if count != n:
        raise RuntimeError(f"{alias}: decoded {count} frames, the encoder saw {n}")


def rows_of(alias, w, h, fps, n):
    idx = sample_indices(n, fps)
    assert len(idx) == expected_samples(n, fps)
    return [{"video": alias, "frame": i, "time_s": round(i / fps, 3),
             "group": group_of(alias, i, fps, GROUP_S), "file": f"frames/{alias}/{alias}_{i:06d}.png",
             "width": w, "height": h, "fps": fps, "coded_frames": n} for i in idx]


def main():
    only = sys.argv[1:]                     # aliases: reference frames only, no manifest
    for alias in only:
        w, h, fps = probe(source_path(alias))
        reference(alias, w, h, fps, source_frames(alias))
    if only:
        return
    rows = []
    for alias in ALIASES:
        w, h, fps = probe(source_path(alias))
        n = source_frames(alias)
        reference(alias, w, h, fps, n)
        rows += rows_of(alias, w, h, fps, n)
        print(alias, n, "frames ->", len(rows_of(alias, w, h, fps, n)), "sampled",
              flush=True)
    for k, r in enumerate(rows, start=1):
        r["id"] = k
    (DATA / "manifest.json").write_text(json.dumps(rows, indent=1))
    hik = [r for r in rows if r["video"] in HIK]
    (DATA / "manifest_hik.json").write_text(json.dumps(hik, indent=1))
    print(len(rows), "sampled frames,", len({r["group"] for r in rows}), "groups;",
          len(hik), "Hikvision")


if __name__ == "__main__":
    main()
