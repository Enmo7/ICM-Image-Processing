"""Encoder-detector settings vs the judge: would another setting have kept more persons?

    .venv/Scripts/python scripts/w2/enc_recall.py --tag yolo11m_person
        --config 640:0.25 --config 1280:0.25 ...

Runs the encoder's own detector (edge/detect.Detector.detect: yolo26s, fp16, persons)
on the SAMPLED SOURCE frames (data/w2/frames, the pictures the encoder received) with
each imgsz:conf setting, builds the keep map it would give (edge/boxes.keep_map) and
reports, against the judge's confident persons on the same frame (score >= 0.5):
  covered - mean keep over the person's box >= 0.5;  enc_rec - IoU >= 0.5 with a box.
The detection here is on the judged frame itself (zero lag), so 640:0.25 is the live
setting without the hold between detections. NOT a measure of the hold: on the 7
public clips every judged frame is already a detection frame in the arms too (N =
round(0.5 s x fps) divides round(fps)), so the gap to keep_cover.py's numbers is ~0 by
construction; hold_cover.py measures the hold (review, 2026-12-01).
Diagnosis only (after q1's curves were seen): not a rule input.
Output: results/w2/enc_recall_<tag>.json and a table on stdout.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
from edge.boxes import keep_map                      # noqa: E402
from edge.detect import Detector                     # noqa: E402
from edge.offline_cli import YOLO26S                 # noqa: E402
from icm.sizes import size_label                     # noqa: E402
from keep_cover import hit, mean_keep                # noqa: E402
from sources import DATA, RESULTS                    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="yolo11m_person")
    ap.add_argument("--config", action="append", required=True, help="IMGSZ:CONF")
    a = ap.parse_args()
    gt = json.loads((DATA / f"gt_{a.tag}.json").read_text())
    persons = defaultdict(list)
    for ann in gt["annotations"]:
        if not ann["iscrowd"]:
            x, y, w, h = ann["bbox"]
            persons[ann["image_id"]].append((x, y, x + w, y + h))
    man = json.loads((DATA / "manifest.json").read_text())
    out = {}
    for cfg in a.config:
        imgsz, conf = int(cfg.split(":")[0]), float(cfg.split(":")[1])
        det = Detector(YOLO26S, every=1, imgsz=imgsz, conf=conf)
        s = defaultdict(lambda: defaultdict(int))
        for m in man:
            frame = cv2.imread(str(DATA / m["file"]))
            enc = [b[:4] for b in det.detect(frame)]
            grid = keep_map(enc, m["width"], m["height"])
            s["all"]["kept_area"] += float(grid.mean())
            s["all"]["frames"] += 1
            for box in persons[m["id"]]:
                bin_ = size_label((box[2] - box[0]) * (box[3] - box[1]))
                for key in ("all", bin_, "hik" if m["video"].startswith("hik") else "pub"):
                    s[key]["n"] += 1
                    s[key]["covered"] += mean_keep(grid, box) >= 0.5
                    s[key]["enc_hit"] += hit(box, enc)
        out[cfg] = {k: dict(v) for k, v in s.items()}
        print(f"yolo26s imgsz {imgsz} conf {conf}: mean kept share of the frame "
              f"{s['all']['kept_area'] / s['all']['frames']:.3f}")
        for k in ("all", "pub", "hik", "large", "medium", "small"):
            if s[k]["n"]:
                print(f"  {k:7}{s[k]['n']:7d}  covered {s[k]['covered'] / s[k]['n']:.3f}"
                      f"  enc_rec {s[k]['enc_hit'] / s[k]['n']:.3f}", flush=True)
        del det
    (RESULTS / f"enc_recall_{a.tag}.json").write_text(json.dumps(
        {"tag": a.tag, "weights": YOLO26S.name, "configs": out}, indent=1))


if __name__ == "__main__":
    main()
