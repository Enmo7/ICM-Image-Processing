"""The pieces of the training loop that are not the loop itself."""
import argparse

import torch

from objective import objective


def arguments():
    """Command line of finetune.py."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", type=int, required=True)
    ap.add_argument("--gamma", type=float, required=True, help="0 = size-blind")
    ap.add_argument("--lambda-t", type=float, required=True, help="detection loss; 0 = off")
    ap.add_argument("--lambda-f", type=float, default=0.0, help="feature distance; 0 = off")
    ap.add_argument("--mse-scale", type=float, default=1.0,
                    help="multiplies lambda_d; below 1 frees bits pixels no longer claim")
    ap.add_argument("--rate-weight", type=float, default=1.0,
                    help="price of bits in cells of tiny/small boxes (rate_weight.py); 1 = off")
    ap.add_argument("--aux-alpha", type=float, default=0.0,
                    help="Iino et al.'s auxiliary branch on the latent (aux_branch.py); 0 = off")
    ap.add_argument("--aux-lr", type=float, default=1e-4, help="the branch's learning rate")
    ap.add_argument("--aux-warmup", type=int, default=4000,
                    help="steps the branch trains alone before the codec moves")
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
    return ap.parse_args()


def optimizers(model, lr):
    """Network weights and the entropy bottleneck's quantiles train separately."""
    aux = [p for n, p in model.named_parameters() if n.endswith(".quantiles")]
    net = [p for n, p in model.named_parameters() if not n.endswith(".quantiles")]
    return torch.optim.Adam(net, lr=lr), torch.optim.Adam(aux, lr=1e-3)


def validate(model, terms, loader, device, lambda_d, rho=1.0):
    """Mean objective on the fixed val crops, under the same noise-free forward pass."""
    model.eval()
    rows = []
    with torch.no_grad():
        for x, boxes in loader:
            x = x.to(device)
            rows.append(objective(model(x), x, boxes, lambda_d, terms, rho)[1])
    model.train()
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
