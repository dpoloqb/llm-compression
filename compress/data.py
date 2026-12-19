import torch
from datasets import load_dataset


def load_windows(tok, count=128, length=2048):
    train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ids = tok("\n\n".join(train["text"]), return_tensors="pt").input_ids[0]
    n = len(ids) // length
    if n < count:
        raise ValueError("Недостаточно полных окон для калибровки")
    windows = ids[:n * length].reshape(n, length)
    indices = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    return windows[indices[:count]]
