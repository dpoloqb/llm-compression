import math

import torch
import torch.nn.functional as F


def window_nll(model, window):
    device = next(model.parameters()).device
    x = window.to(device).unsqueeze(0)
    with torch.inference_mode():
        logits = model(input_ids=x, use_cache=False).logits
    logits = logits[0, :-1].float()
    targets = x[0, 1:]
    nll = F.cross_entropy(logits, targets, reduction="none")
    return nll.double().sum().item()


def evaluate(model, windows):
    total = 0.0
    for window in windows:
        total += window_nll(model, window)
    N = len(windows) * 2047
    L = total / N
    return {"L": L, "ppl": math.exp(L), "N": N}