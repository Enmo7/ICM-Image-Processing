"""How much of the detection loss can a codec change at all? Measures it on fixed crops.

    python scripts/train/task_floor.py --quality 3 --gamma 1 --weights W.pt
        --checkpoint runs/finetune/A/best.pth runs/finetune/B/best.pth

Prints the task term on the ORIGINAL crops (the floor no codec can beat), on the
pre-trained MSE model, and on each checkpoint, for the train and val splits. Original
to MSE is the room a fine-tuned codec has. A gain on train but not on val means
overfitting; no gain on either means the training itself is not moving the term.
"""
import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codecs"))
from cheng_model import load_codec                  # noqa: E402
from crops import Crops, collate                    # noqa: E402
from frozen_detector import FrozenDetector          # noqa: E402


@torch.no_grad()
def mean_task(model, detector, loader, device):
    """Mean task term over the crops; model None scores the original crops."""
    total = []
    for x, boxes in loader:
        x = x.to(device)
        shown = x if model is None else model(x)["x_hat"].clamp(0, 1)
        total.append(detector(shown, boxes).item())
    return sum(total) / len(total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", type=int, required=True)
    ap.add_argument("--gamma", type=float, required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--checkpoint", nargs="*", default=[])
    ap.add_argument("--gt", default="data/coco/gt_val500.json")
    ap.add_argument("--data", default="data/coco")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.25)
    detector = FrozenDetector(a.weights, a.gamma, a.device)
    names = ["original", "mse", *a.checkpoint]
    print("model".ljust(44) + "train".rjust(8) + "val".rjust(8))
    for name in names:
        ckpt = name if name in a.checkpoint else None
        model = None if name == "original" else load_codec(a.quality, ckpt).to(a.device)
        row = []
        for split in ("train", "val"):
            crops = Crops(a.gt, a.data, split, a.crop, fixed=True)
            row.append(mean_task(model, detector, DataLoader(crops, 2, collate_fn=collate),
                                 a.device))
        print(name.ljust(44) + "".join(f"{v:8.3f}" for v in row), flush=True)


if __name__ == "__main__":
    main()
