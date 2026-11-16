"""The training objective: L = R + lambda_d * D + sum of lambda_k * machine term k.

R is the estimated rate in bits per pixel, D the MSE on the 0-255 scale, as CompressAI
trains its pre-trained models. Each quality level keeps its own lambda_d, so the
fine-tuned model starts on the operating point it was trained for and only the machine
terms move it. The machine terms are the size-weighted detection loss ("task",
weighted_loss.py) and the size-weighted feature distance ("feat", feature_loss.py); a
run uses one or both. Estimated rate is for training only: reported rates come from the
real entropy coder (scripts/codecs/cheng2020.py).
"""
import math

import torch.nn.functional as F

from rate_weight import cell_weights, weighted_rate

# lambda of each pre-trained MSE quality level (CompressAI model zoo).
LAMBDA_MSE = {1: 0.0018, 2: 0.0035, 3: 0.0067, 4: 0.0130, 5: 0.0250, 6: 0.0483}


def rate_bpp(likelihoods, n_pixels):
    """Estimated bits per pixel from the entropy model's likelihoods."""
    return sum(-v.log().sum() for v in likelihoods.values()) / (math.log(2) * n_pixels)


def machine_terms(detector, lambda_t, feature, lambda_f):
    """[(name, lambda, fn(x_hat, x, boxes))] for the terms this run uses."""
    terms = []
    if lambda_t > 0:
        terms.append(("task", lambda_t, lambda x_hat, x, boxes: detector(x_hat, boxes)))
    if lambda_f > 0:
        terms.append(("feat", lambda_f, feature))
    return terms


def objective(out, x, boxes, lambda_d, terms, rho=1.0):
    """(total loss, dict of its parts as floats, for the log).

    rho < 1 discounts the bits of latent cells touched by small boxes (rate_weight.py);
    "bpp" in the log stays the true estimate, "rate_w" is what the loss saw."""
    n_pixels = x.shape[0] * x.shape[2] * x.shape[3]
    rate = rate_bpp(out["likelihoods"], n_pixels)
    dist = F.mse_loss(out["x_hat"], x) * 255 ** 2
    x_hat = out["x_hat"].clamp(0, 1)
    parts = {"bpp": rate.item(), "mse": dist.item()}
    if rho != 1.0:
        assert x.shape[2] == x.shape[3], "rate weights assume square crops"
        weights = cell_weights(boxes, x.shape[0], x.shape[2], rho)
        rate = weighted_rate(out["likelihoods"], weights, n_pixels)
        parts["rate_w"] = rate.item()
    total = rate + lambda_d * dist
    for name, lam, fn in terms:
        value = fn(x_hat, x, boxes)
        total = total + lam * value
        parts[name] = value.item()
    return total, {"loss": total.item(), **parts}
