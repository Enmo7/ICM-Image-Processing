"""q3 report-only: judge persons inside each arm's keep map, by size; kept share of frame.

    .venv/Scripts/python scripts/w2/q3_cover.py --tag yolo11m_person [--cq 26]

rules/video_w2_q3.yaml report_only: "share of judge persons inside the keep map, by
size, per arm (as q1_diagnosis)" and "kept share of the frame". Exactly keep_cover.py's
method (whose helpers it imports), run on each q3 arm's own box cache and decoded
frames, plus q1's w2_roi (640 px) as the reference row:
  covered   - mean keep over the person's box >= 0.5 (keep map rebuilt from the newest
              detection frame <= the judged frame, as edge/offline.py)
  enc_rec   - the arm's own detector found the person (IoU >= 0.5)
  roi_rec / plain_rec - the judge finds it on the arm's / plain decoded frame, same CQ
  roi|cov / pl|cov - the same two recalls among the COVERED persons only (review)
  kept      - mean keep value over the sampled frames (share of the frame kept sharp)
Output: results/w2/q3_cover_<tag>.json and a table. Not a rule input.
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from keep_cover import hit, judge_boxes, mean_keep    # also puts the repo on sys.path
from q3_arms import Q3, arm_dir
from sources import ALIASES, DATA, ENC, RESULTS

from edge.boxes import keep_map                                 # noqa: E402
from icm.sizes import size_label                                # noqa: E402

ARMS = {"w2_roi": "boxes_yolo26s.json", **{c: None for c in Q3}}


def boxes_of(alias, codec):
    f = ENC / alias / ARMS[codec] if ARMS[codec] else arm_dir(alias, codec) / "boxes.json"
    dets = json.loads(f.read_text())
    return np.array(sorted(map(int, dets))), dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="yolo11m_person")
    ap.add_argument("--cq", type=int, default=26)
    a = ap.parse_args()
    gt = json.loads((DATA / f"gt_{a.tag}.json").read_text())
    man = {m["id"]: m for m in json.loads((DATA / "manifest.json").read_text())}
    persons = defaultdict(list)
    for g in gt["annotations"]:
        if not g["iscrowd"]:                              # no ignore band
            x, y, w, h = g["bbox"]
            persons[g["image_id"]].append((x, y, x + w, y + h))
    plain, out = judge_boxes("w2_plain", a.cq, a.tag), {}
    print(f"{a.tag}, CQ {a.cq}: share of judge persons (score >= 0.5 on the source)")
    print(f"{'arm':8}{'group':8}{'n':>6}{'covered':>9}{'enc_rec':>9}{'roi_rec':>9}"
          f"{'plain_rec':>10}{'roi|cov':>9}{'pl|cov':>9}{'kept':>7}")
    for codec in ARMS:
        roi, s = judge_boxes(codec, a.cq, a.tag), defaultdict(lambda: defaultdict(float))
        cache = {al: boxes_of(al, codec) for al in ALIASES}
        for i, m in man.items():
            keys, dets = cache[m["video"]]
            enc = [b[:4] for b in dets[str(keys[np.searchsorted(keys, m["frame"], "right") - 1])]]
            grid = keep_map(enc, m["width"], m["height"])
            s["all"]["kept"] += float(grid.mean())
            s["all"]["frames"] += 1
            for box in persons[i]:
                row = {"n": 1, "covered": mean_keep(grid, box) >= 0.5, "enc_hit": hit(box, enc),
                       "roi_hit": hit(box, roi[i]), "plain_hit": hit(box, plain[i])}
                # review: recall among the COVERED persons only (is a covered person kept?)
                row |= {"roi_cov": row["covered"] and row["roi_hit"],
                        "plain_cov": row["covered"] and row["plain_hit"]}
                for key in ("all", size_label((box[2] - box[0]) * (box[3] - box[1])),
                            "hik" if m["video"].startswith("hik") else "pub"):
                    for f, v in row.items():
                        s[key][f] += int(v)
        out[codec] = {k: dict(v) for k, v in s.items()}
        for k in ("all", "large", "medium", "small", "pub", "hik"):
            n = s[k]["n"]
            if n:
                kept = f"{s['all']['kept'] / s['all']['frames']:7.3f}" if k == "all" else ""
                c = max(s[k]["covered"], 1)
                print(f"{codec:8}{k:8}{int(n):6d}" + "".join(f"{s[k][f] / n:9.3f}" for f in
                      ("covered", "enc_hit", "roi_hit")) + f"{s[k]['plain_hit'] / n:10.3f}"
                      + f"{s[k]['roi_cov'] / c:9.3f}{s[k]['plain_cov'] / c:9.3f}" + (kept or ""))
    (RESULTS / f"q3_cover_{a.tag}.json").write_text(json.dumps(
        {"tag": a.tag, "cq": a.cq, "arms": out}, indent=1))


if __name__ == "__main__":
    main()
