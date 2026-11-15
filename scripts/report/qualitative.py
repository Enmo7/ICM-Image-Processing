"""Qualitative figure for the report: the same small objects through three codecs at about
the same rate.

    python scripts/report/qualitative.py --tag yolo11m --out figures/m2_qualitative.png

Images are chosen by a rule fixed before looking at any result: the --n test images with
the most tiny + small ground-truth boxes. Nothing is hand-picked, so the figure may show a
loss as easily as a gain. Each panel is cropped to the region that holds those boxes.
Green: ground-truth tiny/small boxes the detector found (IoU >= 0.5, same class, score >=
--score). Red: the ones it missed. The title gives this image's real bpp and the count
found. The output holds COCO image content (Flickr licences): it is gitignored.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib.patches import Rectangle                         # noqa: E402
from PIL import Image                                            # noqa: E402

from boxes import found, small_boxes                             # noqa: E402

# (codec, setting, panel title): mean test bpp 0.278 / 0.255 / 0.256
PANELS = [("x265_crf", "crf42", "x265 (CRF 42)"),
          ("cheng2020_mse", "q2", "cheng2020, MSE (q2)"),
          ("cheng2020_task_g00", "q3", "cheng2020, fine-tuned (q3)")]


def load(a, codec, setting):
    """(detections by image id, bpp by image id) of one codec setting."""
    base = Path(a.results) / codec / setting
    dets = {}
    for d in json.loads((base / f"dets_{a.tag}.json").read_text()):
        dets.setdefault(d["image_id"], []).append(d)
    return dets, {int(k): v for k, v in json.loads((base / "bpp.json").read_text()).items()}


def crop_window(gts, width, height, margin=40):
    """Pixel window around all the given boxes, plus a margin."""
    x0 = max(0, min(g["bbox"][0] for g in gts) - margin)
    y0 = max(0, min(g["bbox"][1] for g in gts) - margin)
    x1 = min(width, max(g["bbox"][0] + g["bbox"][2] for g in gts) + margin)
    y1 = min(height, max(g["bbox"][1] + g["bbox"][3] for g in gts) + margin)
    return x0, y0, x1, y1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/coco/gt_val500_test.json")
    ap.add_argument("--results", default="results/coco")
    ap.add_argument("--decoded", default="data/coco/decoded")
    ap.add_argument("--tag", default="yolo11m")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--score", type=float, default=0.25)
    ap.add_argument("--out", default="figures/m2_qualitative.png")
    a = ap.parse_args()
    gt = json.loads(Path(a.gt).read_text())
    small = small_boxes(gt["annotations"])
    chosen = [i for i, _ in Counter(g["image_id"] for g in small).most_common(a.n)]
    info = {im["id"]: im for im in gt["images"]}
    runs = [load(a, c, s) for c, s, _ in PANELS]

    fig, axes = plt.subplots(len(chosen), len(PANELS), figsize=(12, 3.6 * len(chosen)))
    for row, image_id in enumerate(chosen):
        gts = [g for g in small if g["image_id"] == image_id]
        im = info[image_id]
        x0, y0, x1, y1 = crop_window(gts, im["width"], im["height"])
        for col, ((codec, setting, title), (dets, bpp)) in enumerate(zip(PANELS, runs)):
            path = Path(a.decoded) / codec / setting / "val2017" / f"{image_id:012d}.png"
            ax = axes[row][col]
            ax.imshow(Image.open(path).convert("RGB").crop((x0, y0, x1, y1)))
            hit = found(gts, dets.get(image_id, []), a.score)
            for g, ok in zip(gts, hit):
                bx, by, bw, bh = g["bbox"]
                ax.add_patch(Rectangle((bx - x0, by - y0), bw, bh, fill=False, lw=1.5,
                                       ec="lime" if ok else "red"))
            ax.set_title(f"{title}\n{bpp[image_id]:.3f} bpp, found {sum(hit)}/{len(gts)}",
                         fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f"images {chosen} -> {a.out}")


if __name__ == "__main__":
    main()
