"""Does a box ever reach the detection loss? Share of boxes with an assigned anchor, by size.

    python scripts/train/assigned_share.py --weights W.pt --quality 3 [--split val]

The size weight of the task loss acts only through anchors the assigner gives to a box.
A box with no anchor sends no gradient, whatever its weight. This counts, per COCO size
bin, the boxes that got at least one anchor, on original crops and after the MSE codec.
If tiny boxes rarely get one, boosting their weight cannot work, which would explain why
gamma = 1 did not help (RESULTS.md, 2026-11-03).
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codecs"))
from cheng_model import load_codec                  # noqa: E402
from crops import Crops, collate                    # noqa: E402
from frozen_detector import FrozenDetector          # noqa: E402
from icm.sizes import size_label                    # noqa: E402

BINS = ("tiny", "small", "medium", "large")


@torch.no_grad()
def count(detector, loader, model, device):
    """(Counter of boxes, Counter of boxes with an anchor), per size bin."""
    seen, hit = Counter(), Counter()
    for x, boxes in loader:
        x = x.to(device)
        shown = x if model is None else model(x)["x_hat"].clamp(0, 1)
        out = detector.loss.assign(detector.model(shown), boxes)
        gt_bboxes, mask_gt, fg_mask, gt_idx = out[6], out[7], out[10], out[11]
        for b in range(gt_bboxes.shape[0]):
            got = set(gt_idx[b][fg_mask[b]].tolist())
            for j in range(gt_bboxes.shape[1]):
                if not mask_gt[b, j]:
                    continue
                w, h = (gt_bboxes[b, j, 2:] - gt_bboxes[b, j, :2]).tolist()
                label = size_label(w * h)
                seen[label] += 1
                hit[label] += j in got
    return seen, hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--quality", type=int, default=3)
    ap.add_argument("--split", default="val")
    ap.add_argument("--gt", default="data/coco/gt_val500.json")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    detector = FrozenDetector(a.weights, 0.0, a.device)
    crops = Crops(a.gt, "data/coco", a.split, a.crop, fixed=True, repeat=4)
    loader = DataLoader(crops, 2, collate_fn=collate)
    print("images".ljust(10) + "".join(b.rjust(16) for b in BINS))
    for name, model in (("original", None),
                        ("mse", load_codec(a.quality).to(a.device))):
        seen, hit = count(detector, loader, model, a.device)
        print(name.ljust(10) + "".join(f"{hit[b]:5d}/{seen[b]:<4d}{hit[b] / max(seen[b], 1):5.0%}"
                                       .rjust(16) for b in BINS), flush=True)


if __name__ == "__main__":
    main()
