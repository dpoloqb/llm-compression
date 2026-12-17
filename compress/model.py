import copy
import os
import platform

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from compress.branch_a import merge_mlp
from compress.stats import collect_gram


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
        if isinstance(m, torch.nn.Linear) and m.bias is not None:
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
