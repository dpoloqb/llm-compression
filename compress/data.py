import torch
from datasets import load_dataset


def to_stream(lines, tok):
    text = "\n\n".join(lines)
    return tok(text, return_tensors="pt").input_ids[0]


def to_windows(ids, seqlen=2048):
    n = len(ids) // seqlen
    return ids[: n * seqlen].reshape(n, seqlen)


def load_windows(tok):
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    train_w = to_windows(to_stream(ds["train"]["text"], tok))
    val_w = to_windows(to_stream(ds["validation"]["text"], tok))
    test_w = to_windows(to_stream(ds["test"]["text"], tok))
    half = len(val_w) // 2
    return {"train": train_w, "stop": val_w[:half], "check": val_w[half:], "test": test_w}


def calib_indices(n_windows, seed, k=128):
    gen = torch.Generator().manual_seed(seed)
    return torch.randperm(n_windows, generator=gen)[:k]