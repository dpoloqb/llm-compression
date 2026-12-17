import copy
import os
import platform

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from compress.branch_a import merge_mlp
from compress.branch_b import PifaLinear, factorize
from compress.stats import PROJECTIONS, collect_gram, collect_moments, input_probe


def setup():
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "fp32_precision"):       # PyTorch >= 2.9
        torch.backends.fp32_precision = "ieee"
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else (platform.processor() or platform.machine()),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "tf32": "off",
    }
    return device, env


def load_model(name, dtype, device):
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation="eager")
    model.eval()
    model.to(device)
    tok = AutoTokenizer.from_pretrained(name)
    return model, tok


def to_fp32(model):
    copied = copy.deepcopy(model)
    copied.float()
    return copied


def count_sizes(model):
    layers = model.model.decoder.layers
    sizes = {"S": 0, "bias": 0, "ln": 0}
    for p in layers.parameters():
        if p.ndim == 2:
            sizes["S"] += p.numel()
    for m in layers.modules():
        if isinstance(m, (torch.nn.Linear, PifaLinear)) and m.bias is not None:
            sizes["bias"] += m.bias.numel()
        elif isinstance(m, torch.nn.LayerNorm):
            sizes["ln"] += m.weight.numel() + m.bias.numel()
    return sizes


@torch.no_grad()
def linear32(weight, bias):
    out_dim, in_dim = weight.shape
    layer = torch.nn.Linear(in_dim, out_dim, device=weight.device, dtype=torch.float32)
    layer.weight.copy_(weight)
    layer.bias.copy_(bias)
    return layer.eval()


@torch.no_grad()
def compress_opt(original, windows, k, method=merge_mlp, first_only=False):
    model = copy.deepcopy(original)
    layers = model.model.decoder.layers
    details, outputs64 = [], []
    for i, layer in enumerate(layers):
        gram = collect_gram(model, i, windows)
        params = (*layer.fc1.parameters(), *layer.fc2.parameters())
        weights, info = method(params, gram, k, verify=first_only)
        layer.fc1 = linear32(*weights[:2])
        layer.fc2 = linear32(*weights[2:])
        details.append(info)
        outputs64.append(weights[2:])
        if first_only:
            break
    saved = 2 * model.config.hidden_size * k * len(details)
    assert count_sizes(model)["S"] == count_sizes(original)["S"] - saved
    return model, details, outputs64


@torch.no_grad()
def compress_pifa(original, windows, attention, mlp, probe=False):
    model, control = copy.deepcopy(original), copy.deepcopy(original)
    pairs, details = [], []
    expected = count_sizes(original)
    expected['S'] = 0
    indices = 0
    maxima = {key: 0.0 for key in ('W_p', 'C_p', 'plain_W_p', 'plain_C_p')}
    for i, layer in enumerate(model.model.decoder.layers):
        moments = collect_moments(model, i, windows)
        diag = input_probe(layer, moments) if probe else {}
        for name in PROJECTIONS:
            dense = layer.get_submodule(name)
            m, n = dense.weight.shape
            r = attention if name.startswith('self_attn.') else mlp
            C = moments[name]
            factors, error = factorize(dense.weight, C, r, verify=probe and i == 0 and name == PROJECTIONS[0],
                                       diagnostics=diag.setdefault(name, {}) if probe else None)
            plain, baseline = factorize(dense.weight, C, r, plain=True)
            assert error <= baseline + 1e-9*(1+baseline.abs())
            for key, tensor in zip(maxima, (*factors[1:], *plain[1:]), strict=True):
                maxima[key] = max(maxima[key], tensor.abs().max().item())
            module = PifaLinear(factors, dense.bias).eval()
            layer.set_submodule(name, module)
            control.model.decoder.layers[i].set_submodule(name, PifaLinear(plain, dense.bias).eval())
            pairs.append((module, factors[1:]))
            expected['S'] += r*(m+n-r)
            indices += r
        if probe:
            details.append(diag)
    assert count_sizes(model) == count_sizes(control) == expected
    return model, control, pairs, dict(indices=indices, maxima=maxima, diagnostics=details)
