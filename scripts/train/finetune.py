"""Fine-tune one pre-trained cheng2020-attn quality level against the frozen detector.

    python scripts/train/finetune.py --quality 3 --gamma 1.0 --lambda-t 0.2 [--lambda-f F]
        --weights yolo11m.pt --out runs/finetune/q3_g10

Trains on the train split, never sees the test split. Writes best.pth (lowest loss on
fixed val crops), last.pth (the final step), log.jsonl (one line per validation) and
config.json. Load a model with scripts/codecs/cheng2020.py --checkpoint.

Why last.pth: in the first study the size-weighted runs were picked at earlier steps
than the size-blind ones while the rate was still falling, so the two were not compared
at the same point of training. Comparisons from 2026-11-15 on use last.pth.
"""
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codecs"))
from aux_training import AuxTerm                                # noqa: E402
from cheng_model import load_codec                              # noqa: E402
from crops import Crops, collate                                # noqa: E402
from feature_loss import FeatureLoss                            # noqa: E402
from frozen_detector import FrozenDetector                      # noqa: E402
from objective import LAMBDA_MSE, machine_terms, objective      # noqa: E402
from training_parts import arguments, optimizers, validate      # noqa: E402


def main():
    a = arguments()
    torch.manual_seed(a.seed)
    torch.cuda.set_per_process_memory_fraction(a.gpu_share)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))

    lambda_d = LAMBDA_MSE[a.quality] * a.mse_scale
    model = load_codec(a.quality).to(a.device).train()
    detector = FrozenDetector(a.weights, a.gamma, a.device)
    frozen = detector.snapshot()
    feature = FeatureLoss(detector.model, a.gamma)
    terms = machine_terms(detector, a.lambda_t, feature, a.lambda_f)
    net_opt, aux_opt = optimizers(model, a.lr)
    train = DataLoader(Crops(a.gt, a.data, "train", a.crop), a.batch, shuffle=True,
                       num_workers=2, collate_fn=collate, drop_last=True,
                       persistent_workers=True)
    val = DataLoader(Crops(a.gt, a.data, "val", a.crop, fixed=True, repeat=4), a.batch,
                     collate_fn=collate)
    branch = None               # Iino et al.'s auxiliary branch, when --aux-alpha > 0
    if a.aux_alpha > 0:
        branch = AuxTerm(model, a.device, a.aux_lr)
        branch.warm_up(model, train, a.aux_warmup, a.device, out / "warmup.jsonl")
        terms.append(("aux", a.lambda_t * a.aux_alpha, branch))

    best, step = float("inf"), 0
    while step < a.steps:
        for x, boxes in train:
            x = x.to(a.device)
            loss, _ = objective(model(x), x, boxes, lambda_d, terms, a.rate_weight)
            net_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            net_opt.step()
            if branch is not None:
                branch.step()
            aux_opt.zero_grad(set_to_none=True)
            model.aux_loss().backward()
            aux_opt.step()
            step += 1
            if step % a.every == 0 or step == a.steps:
                row = {"step": step, **validate(model, terms, val, a.device, lambda_d,
                                                a.rate_weight)}
                with (out / "log.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(row, flush=True)
                detector.check_unchanged(frozen)
                if row["loss"] < best:
                    best = row["loss"]
                    torch.save(model.state_dict(), out / "best.pth")
            if step == a.steps:
                break
    torch.save(model.state_dict(), out / "last.pth")
    if branch is not None:      # kept for inspection; evaluation never loads it
        torch.save(branch.branch.state_dict(), out / "aux_branch.pth")


if __name__ == "__main__":
    main()
