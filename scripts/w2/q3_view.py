"""q3 viewing: the 1280-px ROI file next to q1's files, in data/compare_w2/<alias>/.

    .venv/Scripts/python scripts/w2/q3_view.py [--only pub_bkk11 ...] [--workers 4]

Not a measurement (q3_decision.txt uses only the curves). Adds, per video:
  roi1280_cq38.mp4         arm A (yolo26s at imgsz 1280) ROI at CQ 38: remux of the
                           measured .hevc (same bytes)
  plain_matched1280.mp4    plain hevc_nvenc at the same average rate as roi1280_cq38,
                           coded exactly as q1's plain_matched (view_encode.code_plain:
                           VBR target, one correction step if off by > 5 %)
  side_by_side_1280.mp4    source | plain (matched to ROI-1280) | ROI-640 CQ 38 (q1) |
                           ROI-1280 CQ 38, each labelled with its kbit/s, 480 px each
  summary_1280.txt         bytes and kbit/s of the new files
Spec (private): data/w2/view/<alias>_q3.json. All of it stays under data/ (git-ignored).
"""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

from q3_arms import q3_hevc
from sampling import kbit_s
from sources import ALIASES, DATA, cut_seconds, source_path
from view_encode import code_plain
from view_make import BASE, FONT, OUT, remux


def match(alias, fps, n):
    """Plain at the ROI-1280 CQ 38 rate (one correction step), as view_encode.one."""
    goal = kbit_s(q3_hevc(alias, "w2_q3A", 38).stat().st_size, n, fps)
    tries, target = [], goal
    for _ in range(2):
        path, got = code_plain(alias, target, fps)
        tries.append({"target_kbit_s": target, "achieved_kbit_s": got, "file": path.name})
        if abs(got / goal - 1) <= 0.05:
            break
        target = target * goal / got
    return {"roi1280_kbit_s": goal, "plain1280_hevc": str(path), "plain1280_kbit_s": got,
            "off_by": got / goal - 1, "tries": tries}


def stack(alias, fps, frames, folder, labels):
    cut = cut_seconds(alias)
    ins = [folder / f for f in ("plain_matched1280.mp4", "roi_cq38.mp4", "roi1280_cq38.mp4")]
    chains = [f"[{k}:v]setpts=N/({fps}*TB),scale=480:-2,drawtext=fontfile='{FONT}':"
              f"text='{t}':x=6:y=6:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6[v{k}]"
              for k, t in enumerate(labels)]
    graph = ";".join(chains) + ";[v0][v1][v2][v3]hstack=inputs=4[out]"
    src = (["-t", f"{cut:g}"] if cut else []) + ["-i", str(source_path(alias))]
    subprocess.run(BASE + [*src, *[x for p in ins for x in ("-i", str(p))],
                           "-filter_complex", graph, "-map", "[out]", "-frames:v", str(frames),
                           "-r", f"{fps}", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
                           "-profile:v", "high", "-pix_fmt", "yuv420p", "-an",
                           str(folder / "side_by_side_1280.mp4")], check=True)


def one(alias):
    q1 = json.loads((DATA / "view" / f"{alias}.json").read_text())   # q1's viewing spec
    fps, n, folder = q1["fps"], q1["frames"], OUT / alias
    spec_path = DATA / "view" / f"{alias}_q3.json"
    spec = json.loads(spec_path.read_text()) if spec_path.is_file() else match(alias, fps, n)
    spec_path.write_text(json.dumps(spec, indent=1))
    remux(q3_hevc(alias, "w2_q3A", 38), fps, folder / "roi1280_cq38.mp4")
    remux(spec["plain1280_hevc"], fps, folder / "plain_matched1280.mp4")
    labels = [f"source {q1['source_kbit_s']:.0f} kbit/s",
              f"plain {spec['plain1280_kbit_s']:.0f} kbit/s",
              f"ROI-640 CQ38 {q1['roi_kbit_s']:.0f} kbit/s",
              f"ROI-1280 CQ38 {spec['roi1280_kbit_s']:.0f} kbit/s"]
    stack(alias, fps, n, folder, labels)
    rows = [(f, (folder / f).stat().st_size) for f in
            ("roi1280_cq38.mp4", "plain_matched1280.mp4", "side_by_side_1280.mp4")]
    rate = {"roi1280_cq38.mp4": spec["roi1280_kbit_s"],
            "plain_matched1280.mp4": spec["plain1280_kbit_s"]}
    (folder / "summary_1280.txt").write_text(
        f"{alias}: files added by q3 (see ../README.txt)\n\n" + "".join(
            f"  {f:24s}{b:>11d}  {rate[f]:8.1f} kbit/s\n" if f in rate else
            f"  {f:24s}{b:>11d}         -\n" for f, b in rows) +
        f"\n  plain target tries: " + "; ".join(
            f"{t['target_kbit_s']:.1f} -> {t['achieved_kbit_s']:.1f}" for t in spec["tries"]) +
        f" (final {100 * spec['off_by']:+.1f} % vs ROI-1280)\n", encoding="utf-8")
    print(alias, "done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, a.only or ALIASES))


if __name__ == "__main__":
    main()
