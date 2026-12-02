"""Review check: are the judged frames the encoder's best case (fresh detections)?

    .venv/Scripts/python scripts/w2/hold_cover.py [--tag yolo11m_person]

Why: edge/offline.py runs yolo26s on every N-th frame (N = round(0.5 s x fps)) and holds
its boxes for the next N - 1 frames. The judged frames are every round(fps)-th frame.
At 30 / 29.97 fps (N 15, stride 30) and 22.25 fps (N 11, stride 22) every judged frame
IS a detection frame, so q1 / q2 see the keep map with zero hold; frames between two
detections (where persons have moved for up to 0.5 s) are never judged. Only the
Hikvision clips (N 12, stride 25) see held boxes (0-11 frames old).
keep_cover.py's "the hold costs nothing (0.846 vs 0.847)" compared two zero-hold
numbers on 7 of the 10 videos, so it does not measure the hold.
This script measures it with the cached boxes only (no decoding, no GPU): coverage of
the judge's persons (mean keep >= 0.5, keep_cover.py) by the keep map of
  as_encoded - the newest detection <= the judged frame (what the arms were judged on);
  one_back   - the detection before that one: boxes N to 2N - 1 frames (0.5-1 s) old,
               an upper bound on what the hold costs between two detections.
The true cost over all frames lies between the two (hold 0 .. N - 1 frames).
Diagnosis after the curves, no rule input. -> results/w2/hold_cover_<tag>.json/.txt
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from keep_cover import keep_map, mean_keep, size_label        # sets sys.path too
from sources import DATA, ENC, RESULTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="yolo11m_person")
    a = ap.parse_args()
    gt = json.loads((DATA / f"gt_{a.tag}.json").read_text())
    man = {m["id"]: m for m in json.loads((DATA / "manifest.json").read_text())}
    cache, maps = {}, {}
    st = defaultdict(lambda: defaultdict(float))
    for ann in (g for g in gt["annotations"] if not g["iscrowd"]):
        m = man[ann["image_id"]]
        v, f = m["video"], m["frame"]
        if v not in cache:
            d = json.loads((ENC / v / "boxes_yolo26s.json").read_text())
            cache[v] = (np.array(sorted(map(int, d))), d)
        keys, dets = cache[v]
        k = int(np.searchsorted(keys, f, "right")) - 1
        x, y, w, h = ann["bbox"]
        box = (x, y, x + w, y + h)
        row = {"n": 1, "fresh": f == keys[k], "lag0": f - keys[k]}
        for name, j in (("as_encoded", k), ("one_back", k - 1)):
            if j < 0:                                   # first detection: no earlier one
                j = k
            key = (v, int(keys[j]))
            if key not in maps:
                maps[key] = keep_map([b[:4] for b in dets[str(keys[j])]],
                                     m["width"], m["height"])
            row[name] = mean_keep(maps[key], box) >= 0.5
            row[f"{name}_lag"] = f - keys[j]
        for g in ("all", "pub" if v.startswith("pub") else "hik", size_label(w * h), v):
            for c, val in row.items():
                st[g][c] += float(val)
    out = {"tag": a.tag, "groups": {g: dict(s) for g, s in st.items()}}
    (RESULTS / f"hold_cover_{a.tag}.json").write_text(json.dumps(out, indent=1))
    lines = [f"{a.tag}: share of judge persons covered by the keep map (mean keep >= 0.5)",
             f"{'group':16}{'n':>6}{'fresh':>7}{'as_enc':>8}{'lag fr':>7}{'one_back':>9}"
             f"{'lag fr':>7}"]
    for g, s in st.items():
        n = s["n"]
        lines.append(f"{g:16}{int(n):6d}{s['fresh'] / n:7.3f}{s['as_encoded'] / n:8.3f}"
                     f"{s['as_encoded_lag'] / n:7.1f}{s['one_back'] / n:9.3f}"
                     f"{s['one_back_lag'] / n:7.1f}")
    lines.append("fresh = share of these persons on a judged frame that is a detection frame;"
                 " lag fr = mean age of the boxes in frames")
    (RESULTS / f"hold_cover_{a.tag}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
