"""Run the frozen detector on EVERY decoded setting that has no detections yet.

    python scripts/detect_all.py --weights W.pt --gt data/real/gt_W.json --tag W
        --data data/real --results results/real [--device cpu] [--imgsz 1280]

The model is loaded once for all settings, and settings already done are skipped, so
the command can be re-run after adding a codec. It also runs the detector on the
reference images themselves into results/<dataset>/reference/none/ (with the reference
file sizes as "bpp"): the sanity check of the pipeline.

Settings guard: a ground truth built by make_pseudo_gt.py carries the detector settings
it was made with. The run uses exactly those (imgsz, thresholds, weights hash) and
stops if the weights differ, unless --force is given. Human-labelled ground truth (COCO,
VisDrone) carries no such block, so the CLI values apply and are recorded in provenance.
"""
import argparse
import json
from pathlib import Path

from icm.categories import category_id, scheme_of
from icm.detect import Detector, DetectorConfig
from icm.layout import decoded_path, dets_file, reference_path, setting_dir
from icm.provenance import sha256, write_provenance


def detect_into(det, gt, path_of, out_file, batch=8):
    """Detections on path_of(image) for every gt image -> out_file (COCO results)."""
    cats = {c["id"] for c in gt["categories"]}
    scheme = scheme_of(gt)
    by_path = {str(path_of(im)): im["id"] for im in gt["images"]}
    missing = [p for p in by_path if not Path(p).is_file()]
    if missing:                                  # a gap would look like a low AP
        raise FileNotFoundError(f"{len(missing)} missing, e.g. {missing[0]}")
    results = [{"image_id": by_path[path], "category_id": category_id(c, scheme),
                "bbox": [x, y, w, h], "score": s}
               for path, boxes in det(list(by_path), batch)
               for x, y, w, h, s, c in boxes if category_id(c, scheme) in cats]
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results))
    print(f"{out_file.parent.parent.name}/{out_file.parent.name}: {len(results)} dets")


def config_from(gt, a):
    """DetectorConfig from the gt's stored settings (pseudo-labels) or from the CLI."""
    stored = gt.get("detector")
    if stored is None:
        return DetectorConfig(a.weights, imgsz=a.imgsz, device=a.device)
    if stored["weights_sha256"] != sha256(a.weights) and not a.force:
        raise SystemExit("weights differ from those that made the ground truth; "
                         "pass --force only if you know why")
    keys = ("imgsz", "conf", "iou", "max_det", "seed")
    return DetectorConfig(a.weights, device=a.device, **{k: stored[k] for k in keys})


def reference_bpp(gt, data_dir):
    """File bits of the reference images over their pixels: a 'rate' for the table."""
    return {str(im["id"]): reference_path(data_dir, im["file_name"]).stat().st_size * 8
            / (im["width"] * im["height"]) for im in gt["images"]}


def main():
    ap = argparse.ArgumentParser()
    for name in ("--weights", "--gt", "--tag", "--data", "--results"):
        ap.add_argument(name, required=True)
    ap.add_argument("--imgsz", type=int, default=1280, help="used if gt stores none")
    ap.add_argument("--device", default="0")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--batch", type=int, default=8, help="smaller fits a GPU memory cap")
    ap.add_argument("--only", nargs="*", default=None,
                    help="these codecs; needed when others cover a different split")
    a = ap.parse_args()
    gt = json.loads(Path(a.gt).read_text())
    cfg = config_from(gt, a)
    det = Detector(cfg)
    record = {"detector": {**cfg.as_dict(), "weights_sha256": sha256(a.weights)},
              "gt": a.gt, "tag": a.tag}

    ref_dir = setting_dir(a.results, "reference", "none")
    if not (ref_dir / f"dets_{a.tag}.json").is_file():
        detect_into(det, gt, lambda im: reference_path(a.data, im["file_name"]),
                    ref_dir / f"dets_{a.tag}.json")
        (ref_dir / "bpp.json").write_text(json.dumps(reference_bpp(gt, a.data)))
        write_provenance(ref_dir / f"provenance_{a.tag}.json", record)
    for bpp_file in sorted(Path(a.results).glob("*/*/bpp.json")):
        codec, setting = bpp_file.parent.parent.name, bpp_file.parent.name
        out = dets_file(a.results, codec, setting, a.tag)
        if out.is_file() or codec == "reference" or (a.only and codec not in a.only):
            continue
        detect_into(det, gt, lambda im: decoded_path(a.data, codec, setting,
                                                     im["file_name"]), out, a.batch)
        write_provenance(out.parent / f"provenance_{a.tag}.json", record)


if __name__ == "__main__":
    main()
