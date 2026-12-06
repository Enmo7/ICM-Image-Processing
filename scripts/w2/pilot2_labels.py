"""Pilot v2 (rules/pilot_v2.yaml): manifest and both judges' person labels, made one
recording segment at a time so the PNGs fit on F: (pilot2_parts.py says why).

    W2_SET=pilot PILOT_SPLIT=v2 .venv/Scripts/python scripts/w2/pilot2_labels.py

Exactly v1's labelling (pilot_eval.sh): frames.py's sampled reference frames (1 per s,
the very arrays the encoder was fed, decoded count asserted against the job logs),
week 1's make_pseudo_gt.py per judge (YOLO11m, YOLO26m; imgsz 1280, persons, score
>= 0.5 label, 0.25-0.5 ignore). Only the order of work differs:
  1. data/pilot2/manifest.json for all 24 videos (frames.rows_of, ids from 1), no PNG;
  2. per segment NN: PNGs of cam*_NN, manifest_partNN.json (those rows, same ids),
     make_pseudo_gt.py -> parts/gt_<tag>_NN.json for both judges, PNGs deleted;
  3. gt_<tag>.json = merge_gt of the parts (settings asserted equal).
Resumes: a part whose two label files exist is skipped. Encodes must exist first.
"""
import json
import shutil
import subprocess
import sys

from frames import reference, rows_of, source_frames
from judges import LABELS
from pilot2_parts import merge_gt, parts_by_segment
from sources import ALIASES, DATA, PILOT, ROOT, SPLIT, source_path

sys.path.insert(0, str(ROOT))
from edge.ingest import probe                                   # noqa: E402

TAGS = ["yolo11m_person", "yolo26m_person"]


def main():
    if not (PILOT and SPLIT == "v2"):
        raise SystemExit("run with W2_SET=pilot PILOT_SPLIT=v2")
    info = {a: (*probe(source_path(a)), source_frames(a)) for a in ALIASES}
    rows = [r for a in ALIASES for r in rows_of(a, *info[a])]
    for k, r in enumerate(rows, start=1):
        r["id"] = k
    (DATA / "manifest.json").write_text(json.dumps(rows, indent=1))
    (DATA / "manifest_hik.json").write_text("[]")           # no Hikvision subset
    print(len(rows), "sampled frames,", len({r["group"] for r in rows}), "groups", flush=True)
    (DATA / "parts").mkdir(exist_ok=True)
    for seg, batch in parts_by_segment(ALIASES):
        outs = {t: DATA / "parts" / f"gt_{t}_{seg}.json" for t in TAGS}
        if all(p.is_file() for p in outs.values()):
            continue
        # PNGs of this segment only, the 4 videos in parallel (frames.py <alias>: the same
        # reference(); one process wrote ~0.5 GB/min, PNG compression on one core)
        procs = [subprocess.Popen([sys.executable, "scripts/w2/frames.py", a], cwd=ROOT)
                 for a in batch]
        if any(p.wait() for p in procs):
            raise SystemExit(f"frames.py failed for segment {seg}")
        for a in batch:                                     # all there (else re-made)
            reference(a, *info[a])
        man = DATA / f"manifest_part{seg}.json"
        man.write_text(json.dumps([r for r in rows if r["video"] in batch], indent=1))
        for t, out in outs.items():
            if not out.is_file():
                with open(DATA / "parts" / f"gt_{t}_{seg}.log.txt", "w") as log:
                    subprocess.run([sys.executable, "scripts/make_pseudo_gt.py",
                                    "--weights", LABELS[t][1], "--manifest", str(man),
                                    "--out", str(out), "--classes", "0"], cwd=ROOT,
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
        for a in batch:
            shutil.rmtree(DATA / "frames" / a)
        print("segment", seg, batch, "labelled", flush=True)
    for t in TAGS:
        parts = [json.loads((DATA / "parts" / f"gt_{t}_{s}.json").read_text())
                 for s, _ in parts_by_segment(ALIASES)]
        gt = merge_gt(parts)
        assert [im["id"] for im in gt["images"]] == [r["id"] for r in rows]
        (DATA / f"gt_{t}.json").write_text(json.dumps(gt))
        print(t, len(gt["images"]), "images,", len(gt["annotations"]), "boxes", flush=True)


if __name__ == "__main__":
    main()
