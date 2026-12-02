"""Step 5a (viewing, rules 'viewing'): plain hevc_nvenc at the SAME average rate as ROI CQ 38.

    .venv/Scripts/python scripts/w2/view_encode.py [--only pub_bkk11 ...]

Not a measurement (the decision uses only the q1 numbers): a pair of files the user can
watch to see what the background smoothing buys at an equal byte budget.
Target = the whole-clip payload rate of enc/<alias>/roi_cq38.hevc. The plain file is
coded by edge.offline (the same decoder, encoder settings and 10-s GOP as the plain
arm) in VBR with that average target (edge/offline_cli: `kbpsR`). NVENC's VBR does not
land exactly on a target, so: if the achieved rate is off by > 5 %, the target is
scaled by target / achieved and the file is coded once more (one iteration only, as
asked); both tries are recorded. Spec: data/w2/view/<alias>.json (private).
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from packets import packet_sizes
from sampling import kbit_s
from sources import ALIASES, DATA, ENC, cut_seconds, hevc_path, source_path

ROOT = Path(__file__).resolve().parents[2]


def code_plain(alias, target, fps):
    """Code plain at `target` kbit/s; returns (path, achieved kbit/s)."""
    q = f"kbps{target:.1f}"
    cut = cut_seconds(alias)
    subprocess.run([sys.executable, "-m", "edge.offline", "--file", str(source_path(alias)),
                    "--out", str(ENC / alias), "--boxes", str(ENC / alias / "boxes_yolo26s.json"),
                    "--arm", f"plain:{q}", "--log", f"view_{q}.json",
                    *(["--seconds", f"{cut:g}"] if cut else [])],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    path = ENC / alias / f"plain_{q}.hevc"
    sizes = packet_sizes(path)
    return path, kbit_s(sum(sizes), len(sizes), fps)


def one(alias):
    if (DATA / "view" / f"{alias}.json").is_file():
        return                                       # done by an earlier run
    det = json.loads((ENC / alias / "job_det.json").read_text())
    fps, n = det["fps"], det["source_frames"]
    roi = hevc_path(alias, "roi", 38)
    goal = kbit_s(roi.stat().st_size, n, fps)
    tries, target = [], goal
    for _ in range(2):
        path, got = code_plain(alias, target, fps)
        tries.append({"target_kbit_s": target, "achieved_kbit_s": got, "file": path.name})
        if abs(got / goal - 1) <= 0.05:
            break
        target = target * goal / got                 # one correction step
    spec = {"alias": alias, "fps": fps, "frames": n, "roi_hevc": str(roi),
            "roi_kbit_s": goal, "plain_hevc": str(path), "plain_kbit_s": got,
            "off_by": got / goal - 1, "tries": tries}
    (DATA / "view").mkdir(parents=True, exist_ok=True)
    (DATA / "view" / f"{alias}.json").write_text(json.dumps(spec, indent=1))
    print(alias, f"ROI {goal:.1f} kbit/s, plain {got:.1f} ({100 * (got / goal - 1):+.1f} %),"
          f" {len(tries)} tries", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, a.only or ALIASES))


if __name__ == "__main__":
    main()
