"""The two pieces of the training loop that are not the loop itself."""
import torch

from objective import objective


def optimizers(model, lr):
    """Network weights and the entropy bottleneck's quantiles train separately."""
    aux = [p for n, p in model.named_parameters() if n.endswith(".quantiles")]
    net = [p for n, p in model.named_parameters() if not n.endswith(".quantiles")]
    return torch.optim.Adam(net, lr=lr), torch.optim.Adam(aux, lr=1e-3)


def validate(model, detector, loader, a, lambda_d):
    """Mean objective on the fixed val crops, under the same noise-free forward pass."""
    model.eval()
    rows = []
    with torch.no_grad():
        for x, boxes in loader:
            x = x.to(a.device)
            rows.append(objective(model(x), x, detector, boxes, lambda_d, a.lambda_t)[1])
    model.train()
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
