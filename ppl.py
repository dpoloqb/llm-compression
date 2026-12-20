import argparse
import json
import math
from pathlib import Path

import compress
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_test_windows(tok, length=2048):
    test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("\n\n".join(test["text"]), return_tensors="pt").input_ids[0]
    n = len(ids) // length
    return ids[:n * length].reshape(n, length)


def matrix_size(model):
    return sum(p.numel() for p in model.model.decoder.layers.parameters() if p.ndim == 2)


@torch.inference_mode()
def perplexity(model, windows):
    device = next(model.parameters()).device
    total = 0.0
    for i, window in enumerate(windows, 1):
        x = window.to(device)[None]
        logits = model(input_ids=x, use_cache=False).logits[0, :-1]
        total += F.cross_entropy(logits, x[0, 1:], reduction="sum").item()
        print(f"окно {i}/{len(windows)}", end="\r", flush=True)
    N = len(windows) * (windows.shape[1] - 1)
    L = total / N
    return L, math.exp(L), N


def main(path, dtype):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True)
    torch.backends.fp32_precision = "ieee"
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=getattr(torch, dtype), attn_implementation="eager"
    ).to(device).eval()
    L, ppl, N = perplexity(model, load_test_windows(tok))
    record = dict(model=path, dtype=dtype, device=str(device), width=model.config.ffn_dim,
                  S=matrix_size(model), L=L, ppl=ppl, N=N)
    log_path = Path("results") / "ppl.jsonl"
    log_path.parent.mkdir(exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(record) + "\n")
    print(f"\n{path}: {dtype}, устройство {device}")
    print(f"ширина MLP {record['width']}, размер матриц в блоках S = {record['S']}")
    print(f"loss {L:.6f}, перплексия {ppl:.4f} на {N} токенах WikiText-2 test")
    print(f"Записано в {log_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="Папка сохранённой модели или имя на HuggingFace")
    parser.add_argument("--dtype", choices=("float64", "float32"), default="float64",
                        help="Тип, в котором считается модель")
    args = parser.parse_args()
    main(args.path, args.dtype)
