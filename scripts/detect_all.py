"""Run the frozen detector on EVERY decoded setting that has no detections yet.

    python scripts/detect_all.py --weights W.pt --gt data/real/gt_W.json --tag W
        --data data/real --results results/real [--device cpu]

Same output as scripts/run_detector.py, but the model is loaded once for all settings,
and settings already done are skipped, so the command can be re-run after adding a
codec. Also runs the detector on the reference frames themselves into
results/<dataset>/reference/none/dets_<tag>.json: the sanity check of the pipeline.
"""
import argparse
import json
from pathlib import Path

from icm.detect import Detector, DetectorConfig


def detect_folder(det, gt, images_root, out_file):
    """Detections on <images_root>/<file_name> for every gt image -> out_file."""
    cats = {c["id"] for c in gt["categories"]}
    by_path = {str(Path(images_root) / im["file_name"]): im["id"] for im in gt["images"]}
    missing = [p for p in by_path if not Path(p).is_file()]
    if missing:                                  # a gap would look like a low AP
        raise FileNotFoundError(f"{len(missing)} missing, e.g. {missing[0]}")
    results = [{"image_id": by_path[path], "category_id": c + 1,
                "bbox": [x, y, w, h], "score": s}
               for path, boxes in det(list(by_path))
               for x, y, w, h, s, c in boxes if c + 1 in cats]
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results))
    print(f"{out_file.parent.parent.name}/{out_file.parent.name}: {len(results)} dets")


def main():
    ap = argparse.ArgumentParser()
    for name in ("--weights", "--gt", "--tag", "--data", "--results"):
        ap.add_argument(name, required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    gt = json.loads(Path(a.gt).read_text())
    det = Detector(DetectorConfig(a.weights, imgsz=a.imgsz, device=a.device))
    results = Path(a.results)

    ref_out = results / "reference" / "none" / f"dets_{a.tag}.json"
    if not ref_out.is_file():
        detect_folder(det, gt, a.data, ref_out)
    for bpp_file in sorted(results.glob("*/*/bpp.json")):
        out = bpp_file.parent / f"dets_{a.tag}.json"
        if out.is_file():
            continue
        codec, setting = bpp_file.parent.parent.name, bpp_file.parent.name
        detect_folder(det, gt, Path(a.data) / "decoded" / codec / setting, out)


if __name__ == "__main__":
    main()
