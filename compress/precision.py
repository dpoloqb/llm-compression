import numpy as np
import torch


def stored_half(tensor):
    assert tensor.dtype == torch.float64
    half = tensor.detach().cpu().numpy().astype(np.float16)
    if not np.isfinite(half).all():
        raise OverflowError("Значения fc2 не представимы в fp16")
    return torch.from_numpy(half).to(device=tensor.device, dtype=torch.float32)


@torch.no_grad()
def round_outputs(model, outputs64):
    for layer, (weight, bias) in zip(model.model.decoder.layers, outputs64, strict=True):
        layer.fc2.weight.copy_(stored_half(weight))
        layer.fc2.bias.copy_(stored_half(bias))
