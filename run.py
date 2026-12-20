import argparse
import json
from pathlib import Path

from compress.data import load_windows
from compress.model import compress_opt
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL = "facebook/opt-125m"


def run(k):
    if not 0 <= k < 3072: # k - количество удаляемых нейронов из каждого блока (ширина MLP у OPT-125M 3072)
        raise ValueError("Для OPT-125M нужно 0 ≤ k < 3072")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True)
    torch.backends.fp32_precision = "ieee"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float16, attn_implementation="eager"
    ).double().to(device).eval() # считаем в fp64
    compress_opt(model, load_windows(tok), k)

    output = Path("results") / f"opt-125m-k{k}"
    model.save_pretrained(output)
    tok.save_pretrained(output)
    record = dict(model=MODEL, k=k, width=model.config.ffn_dim, device=str(device), path=str(output))
    with (output.parent / "merge.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(record) + "\n")
    print(f"Ширина MLP: 3072 → {model.config.ffn_dim}. Модель: {output}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("k", type=int, nargs="?", default=3072 // 2,
                        help="Сколько нейронов удалить из каждого блока (по умолчанию половина)")
    run(parser.parse_args().k)
