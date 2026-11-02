"""The training objective: L = R + lambda_d * D + lambda_t * size-weighted detection loss.

R is the estimated rate in bits per pixel, D the MSE on the 0-255 scale, as CompressAI
trains its pre-trained models. Each quality level keeps its own lambda_d, so the
fine-tuned model starts on the operating point it was trained for and only the task
term moves it. Estimated rate is for training only: reported rates come from the real
entropy coder (scripts/codecs/cheng2020.py).
"""
import math

import torch
import torch.nn.functional as F

# lambda of each pre-trained MSE quality level (CompressAI model zoo).
LAMBDA_MSE = {1: 0.0018, 2: 0.0035, 3: 0.0067, 4: 0.0130, 5: 0.0250, 6: 0.0483}


def rate_bpp(likelihoods, n_pixels):
    """Estimated bits per pixel from the entropy model's likelihoods."""
    return sum(-torch.log(v).sum() for v in likelihoods.values()) / (math.log(2) * n_pixels)


def objective(out, x, detector, boxes, lambda_d, lambda_t):
    """(total loss, dict of its parts as floats, for the log)."""
    n_pixels = x.shape[0] * x.shape[2] * x.shape[3]
    rate = rate_bpp(out["likelihoods"], n_pixels)
    dist = F.mse_loss(out["x_hat"], x) * 255 ** 2
    task = detector(out["x_hat"].clamp(0, 1), boxes)
    total = rate + lambda_d * dist + lambda_t * task
    return total, {"loss": total.item(), "bpp": rate.item(), "mse": dist.item(),
                   "task": task.item()}
