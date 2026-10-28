"""Pseudo ground truth: the frozen detector's own output on the reference frames.

    python scripts/make_pseudo_gt.py --weights W.pt --manifest data/real/manifest.json
                                     --out data/real/gt_W.json [--classes 0 2]

Why a confidence BAND, not one threshold:
- score >= --hi     -> ground truth (the detector is sure the object is there).
- --lo <= score < --hi -> iscrowd=1 "ignore" region: the detector itself is unsure, so
  neither finding nor missing it after compression should count.
- score < --lo      -> dropped.
With one threshold, objects near it flip in and out with tiny pixel changes and get
charged to the codec, which inflates every codec's error equally and hides differences.
Defaults (0.5 / 0.25) follow common pseudo-labelling practice; check the sensitivity.

The file records the detector settings (imgsz, thresholds, weights hash) under
"detector": scripts/detect_all.py refuses to evaluate with different settings, because
labels and detections from two different configurations are not comparable.
"""
import argparse
import json
from pathlib import Path

from icm.categories import category_id
from icm.detect import Detector, DetectorConfig
from icm.gt_stats import describe
from icm.layout import reference_path
from icm.provenance import provenance, sha256


def build(manifest, det, classes, hi, lo):
    """COCO dict from the detector's output on every frame of the manifest."""
    root = Path(manifest).parent
    rows = json.loads(Path(manifest).read_text())
    images = [{"id": r["id"], "file_name": r["file"], "width": r["width"],
               "height": r["height"], "group": r["group"]} for r in rows]
    by_path = {str(reference_path(root, r["file"])): r["id"] for r in rows}
    anns = []
    for path, boxes in det(list(by_path)):
        for x, y, w, h, s, c in boxes:
            if (classes and c not in classes) or s < lo:
                continue
            anns.append({"id": len(anns) + 1, "image_id": by_path[path],
                         "category_id": category_id(c, "index1"),
                         "bbox": [x, y, w, h], "area": w * h,
                         "iscrowd": int(s < hi), "score_ref": s})
    used = classes or sorted(det.names)
    cats = [{"id": category_id(c, "index1"), "name": det.names[c]} for c in used]
    return {"images": images, "annotations": anns, "categories": cats,
            "category_scheme": "index1"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--classes", type=int, nargs="*", default=None)
    ap.add_argument("--hi", type=float, default=0.5)
    ap.add_argument("--lo", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    cfg = DetectorConfig(a.weights, imgsz=a.imgsz, device=a.device)
    gt = build(a.manifest, Detector(cfg), a.classes, a.hi, a.lo)
    gt["detector"] = {**cfg.as_dict(), "weights_sha256": sha256(a.weights)}
    gt["pseudo_label"] = {"hi": a.hi, "lo": a.lo, "classes": a.classes}
    gt["provenance"] = provenance({"manifest": a.manifest})
    Path(a.out).write_text(json.dumps(gt))
    print(describe(gt), "->", a.out)


if __name__ == "__main__":
    main()
