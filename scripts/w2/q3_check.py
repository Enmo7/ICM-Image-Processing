"""q3 determinism check: code one arm of one video a second time and compare bytes.

    .venv/Scripts/python scripts/w2/q3_check.py [--alias pub_reus] [--codec w2_q3A]

edge/offline.py claims identical bytes on re-runs (no wall clock, synchronous detector);
q1 checked it at imgsz 640 (results/w2/checks.txt). The 1280-px detector is a new
input, so the claim is re-checked once: a fresh run (new detection, no box cache
reused) into enc/<alias>/<sub>_check/, then md5 of every CQ's stream and of the box
cache vs the run that the curves use. Output: results/w2/q3_checks.txt.
"""
import argparse
import hashlib
import subprocess

from q3_arms import CQS, arm_dir, encode_argv, is_done, q3_hevc
from sources import RESULTS, ROOT


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", default="pub_reus")
    ap.add_argument("--codec", default="w2_q3A")
    a = ap.parse_args()
    if not is_done(a.alias, a.codec):
        raise SystemExit(f"{a.alias} {a.codec}: main run not finished")
    main_dir = arm_dir(a.alias, a.codec)
    check = main_dir.with_name(main_dir.name + "_check")
    if not (check / "job.json").is_file():
        subprocess.run(encode_argv(a.alias, a.codec, out=check), check=True, cwd=ROOT,
                       stdout=subprocess.DEVNULL)
    pairs = [(f"roi_cq{q}.hevc", q3_hevc(a.alias, a.codec, q)) for q in CQS] + \
        [("boxes.json", main_dir / "boxes.json")]
    lines = [f"q3 determinism: {a.alias} {a.codec}, two independent runs of edge.offline "
             "(detector re-run, no cache shared)"]
    same = 0
    for name, ref in pairs:
        x, y = md5(ref), md5(check / name)
        same += x == y
        lines.append(f"  {name:16s} {x}  {y}  {'identical' if x == y else 'DIFFERENT'}")
    lines.append(f"  {same} of {len(pairs)} files identical")
    (RESULTS / "q3_checks.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
