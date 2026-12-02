"""q3 holdout, step 1b: the plain hevc_nvenc CQ grid of the 3 camera recordings.

    W2_SET=holdout .venv/Scripts/python scripts/w2/q3_holdout_plain.py

Same anchor as q1 (rules/video_w2.yaml plain grid CQ 26-50, sources.ARMS) and coded
the way q1's plain streams finally were: through edge.offline's pipe (NVDEC -> BGR ->
hevc_nvenc), not the one-process shortcut (which differed by a few keyframe bytes on
some sources, scripts/w2/plain.py). Run after arm A (q3_encode.py --arms w2_q3A): the
arm's box cache is passed only so that edge.offline needs no detector for a plain-only
pass (plain frames are not touched by boxes). Two processes of <= 5 CQs each, one after
the other, so we never hold more than 5 NVENC sessions next to the main q3 pool.
Logs: data/w2h/enc/<alias>/job_plain_<k>.json (frames.py reads them).
"""
import json
import subprocess
import sys
import time

from q3_arms import arm_dir
from sources import ALIASES, ARMS, ENC, ROOT, hevc_path, source_path

GROUPS = [[26, 30, 34, 38, 42], [46, 50]]
assert sorted(sum(GROUPS, [])) == ARMS["w2_plain"][1]


def sessions():
    """NVENC sessions open on the card now (anyone's): a first run failed with
    'incompatible client key' while the main q3 pool held 10."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=encoder.stats.sessionCount",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout
    return int(out.split()[0])


def done(alias, k, cqs):
    log = ENC / alias / f"job_plain_{k}.json"
    if not log.is_file():
        return False
    s = json.loads(log.read_text())
    return all(s["written"].get(f"plain_cq{q}") == s["source_frames"]
               and hevc_path(alias, "plain", q).is_file() for q in cqs)


def main():
    for alias in ALIASES:
        boxes = arm_dir(alias, "w2_q3A") / "boxes.json"
        if not boxes.is_file():
            raise SystemExit(f"{alias}: run arm A first ({boxes} missing)")
        for k, cqs in enumerate(GROUPS):
            if done(alias, k, cqs):
                continue
            argv = [sys.executable, "-m", "edge.offline", "--file", str(source_path(alias)),
                    "--out", str(ENC / alias), "--boxes", str(boxes),
                    "--arm", "plain:" + ",".join(f"cq{q}" for q in cqs),
                    "--log", f"job_plain_{k}.json", *(["--multi"] if len(cqs) > 1 else [])]
            while sessions() + len(cqs) > 10:     # the card refused an 11th (budget.py)
                time.sleep(15)
            subprocess.run(argv, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
            print(alias, "plain", cqs, "ok", flush=True)


if __name__ == "__main__":
    main()
