"""Detector-checked quality choice: each image gets the lowest level the detector accepts.

    python scripts/adaptive/select_quality.py --codec cheng2020_task_g00_val
        --criterion small --taus 0.5 0.6 0.7 0.8 0.9 1.0 [--select-tag yolo11m]

For every image and every threshold tau, the encoder walks the quality levels from the
lowest up and stops at the first level whose decoded image gives a detector output that
agrees with the output on the original by at least tau (icm/agreement.py); if none
does, the highest level. The decoder is the unchanged codec of that level; the level
index travels in a one-byte header, counted in the bpp (8 bits per image).

Criteria: "all" and "small" (icm/agreement.py), and "psnr" (lowest level whose PSNR
reaches tau dB), the classic content-adaptive control with no detector, kept as the
ablation that tells whether the detector signal or adaptation as such does the work.

Each tau becomes one setting of a new codec, results/<dataset>/<out>/t<tau>/, with
bpp.json and dets_<tag>.json for EVERY detector the source has (the chosen level's
detections), so evaluate_curves.py scores it like any codec, and a codec selected with
one detector can be scored with another. choice.json keeps the level of every image.
--fallback best (second look): an image no level passes gets its best-agreeing level.
"""
import argparse
import json
from pathlib import Path

from icm.agreement import score
from icm.provenance import write_provenance

HEADER_BITS = 8


def load_settings(src):
    """[(name, bpp, extras, {tag: {image_id: [dets]}})] sorted by mean bpp (q1 first)."""
    out = []
    for d in sorted(p for p in src.iterdir() if (p / "bpp.json").is_file()):
        bpp = json.loads((d / "bpp.json").read_text())
        extras = json.loads((d / "extras.json").read_text())
        dets = {}
        for f in d.glob("dets_*.json"):
            per = {}
            for r in json.loads(f.read_text()):
                per.setdefault(str(r["image_id"]), []).append(r)
            dets[f.stem[5:]] = per
        out.append((d.name, bpp, extras, dets))
    return sorted(out, key=lambda s: sum(s[1].values()) / len(s[1]))


def agree(a, setting, ref, img):
    """This level's value of the criterion for this image (PSNR in dB, or agreement)."""
    if a.criterion == "psnr":
        return setting[2][img]["psnr"]
    return score(ref.get(img, []), setting[3][a.select_tag].get(img, []), a.criterion)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/coco")
    ap.add_argument("--gt", default="data/coco/gt_val500.json", help="for image sizes")
    ap.add_argument("--codec", required=True, help="source codec with one dir per level")
    ap.add_argument("--criterion", required=True, choices=["all", "small", "psnr"])
    ap.add_argument("--taus", type=float, nargs="+", required=True)
    ap.add_argument("--select-tag", default="yolo11m", help="detector of the encoder")
    ap.add_argument("--out", default=None, help="name of the new codec")
    ap.add_argument("--fallback", default="top", choices=["top", "best"],
                    help="no level passes: the highest (top) or the best-agreeing (best)")
    a = ap.parse_args()
    res = Path(a.results)
    out_codec = a.out or f"{a.codec}_adapt_{a.criterion}"
    settings = load_settings(res / a.codec)
    ref = {}
    for r in json.loads((res / "reference/none" / f"dets_{a.select_tag}.json").read_text()):
        ref.setdefault(str(r["image_id"]), []).append(r)
    size = {str(im["id"]): im["width"] * im["height"]
            for im in json.loads(Path(a.gt).read_text())["images"]}
    images = sorted(settings[0][1])
    tags = set.intersection(*(set(s[3]) for s in settings))

    for tau in a.taus:
        pick = {}
        for img in images:
            chosen = next((s for s in settings if agree(a, s, ref, img) >= tau), None)
            pick[img] = chosen or (settings[-1] if a.fallback == "top" else
                                   max(settings, key=lambda s: agree(a, s, ref, img)))
        d = res / out_codec / f"t{tau:g}"
        d.mkdir(parents=True, exist_ok=True)
        bpp = {i: s[1][i] + HEADER_BITS / size[i] for i, s in pick.items()}
        (d / "bpp.json").write_text(json.dumps(bpp))
        (d / "extras.json").write_text(json.dumps({i: s[2][i] for i, s in pick.items()}))
        (d / "choice.json").write_text(json.dumps({i: s[0] for i, s in pick.items()}))
        for tag in tags:
            dets = [r for i, s in pick.items() for r in s[3][tag].get(i, [])]
            (d / f"dets_{tag}.json").write_text(json.dumps(dets))
        write_provenance(d / "provenance.json", vars(a))
        counts = {s[0]: sum(1 for v in pick.values() if v is s) for s in settings}
        print(f"{out_codec}/t{tau:g}: mean {sum(bpp.values()) / len(bpp):.4f} bpp, "
              f"levels {counts}", flush=True)


if __name__ == "__main__":
    main()
