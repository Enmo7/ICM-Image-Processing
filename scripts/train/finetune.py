"""Fine-tune one pre-trained cheng2020-attn quality level against the frozen detector.

    python scripts/train/finetune.py --quality 3 --gamma 1.0 --lambda-t 0.05
        --weights yolo11m.pt --out runs/finetune/q3_g10

Trains on the train split, keeps the model with the lowest loss on fixed val crops,
never sees the test split. Output: best.pth (load it with scripts/codecs/cheng2020.py
--checkpoint), log.jsonl (one line per validation) and config.json.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codecs"))
from cheng_model import load_codec                  # noqa: E402
from crops import Crops, collate                    # noqa: E402
from frozen_detector import FrozenDetector          # noqa: E402
from objective import LAMBDA_MSE, objective         # noqa: E402
from training_parts import optimizers, validate     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", type=int, required=True)
    ap.add_argument("--gamma", type=float, required=True, help="0 = size-blind")
    ap.add_argument("--lambda-t", type=float, required=True)
    ap.add_argument("--mse-scale", type=float, default=1.0,
                    help="multiplies lambda_d; below 1 frees bits pixels no longer claim")
    ap.add_argument("--weights", required=True, help="the frozen detector")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gt", default="data/coco/gt_val500.json")
    ap.add_argument("--data", default="data/coco")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--every", type=int, default=250, help="steps between validations")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--crop", type=int, default=384)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu-share", type=float, default=0.25,
                    help="cap on this run's GPU memory; the card is shared with a live system")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    torch.cuda.set_per_process_memory_fraction(a.gpu_share)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))

    lambda_d = LAMBDA_MSE[a.quality] * a.mse_scale
    model = load_codec(a.quality).to(a.device).train()
    detector = FrozenDetector(a.weights, a.gamma, a.device)
    frozen = detector.snapshot()
    net_opt, aux_opt = optimizers(model, a.lr)
    train = DataLoader(Crops(a.gt, a.data, "train", a.crop), a.batch, shuffle=True,
                       num_workers=2, collate_fn=collate, drop_last=True,
                       persistent_workers=True)
    val = DataLoader(Crops(a.gt, a.data, "val", a.crop, fixed=True, repeat=4), a.batch,
                     collate_fn=collate)

    best, step = float("inf"), 0
    while step < a.steps:
        for x, boxes in train:
            x = x.to(a.device)
            loss, _ = objective(model(x), x, detector, boxes, lambda_d, a.lambda_t)
            net_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            net_opt.step()
            aux_opt.zero_grad(set_to_none=True)
            model.aux_loss().backward()
            aux_opt.step()
            step += 1
            if step % a.every == 0 or step == a.steps:
                row = {"step": step, **validate(model, detector, val, a, lambda_d)}
                with (out / "log.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(row, flush=True)
                detector.check_unchanged(frozen)
                if row["loss"] < best:
                    best = row["loss"]
                    torch.save(model.state_dict(), out / "best.pth")
            if step == a.steps:
                break


if __name__ == "__main__":
    main()
