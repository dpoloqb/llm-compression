import json
import math

from compress.model import compress_opt, setup
from compress.alloc import bisect_curve, summarize
from compress.branch_a import drop_mlp, merge_mlp
from compress.evaluate import window_nll
from compress.precision import round_outputs, stored_half
from compress.run import experiment
from compress.stats import activation_gram, collect_gram

import torch
from transformers import OPTConfig, OPTForCausalLM


def tiny_opt():
    setup()
    torch.manual_seed(0)
    config = OPTConfig(hidden_size=8, ffn_dim=16, num_hidden_layers=2,
                       num_attention_heads=2, vocab_size=32, max_position_embeddings=32,
                       activation_function="relu", do_layer_norm_before=True,
                       attn_implementation="eager")
    model = OPTForCausalLM(config).eval().half().float()
    return model, torch.randint(3, 32, (3, 12))


@torch.no_grad()
def check_gram(index):
    model, windows = tiny_opt()
    parts = []
    relu = model.model.decoder.layers[index].activation_fn
    with relu.register_forward_hook(lambda m, args, out: parts.append(out.T)):
        for window in windows:
            model(window[None], use_cache=False)
    expected = activation_gram(torch.cat(parts, dim=1))
    actual = collect_gram(model, index, windows)
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=0)
    print("CPU gram OK", index)


@torch.no_grad()
def check_merge():
    model, windows = tiny_opt()
    layer = model.model.decoder.layers[0]
    layer.fc1.weight[[1, 3]] = 0
    params = (*layer.fc1.parameters(), *layer.fc2.parameters())
    gram = collect_gram(model, 0, windows)
    for k in (0, 1, 8, 16):
        weights, info = merge_mlp(params, gram, k, verify=True)
        assert info["dead"] >= 2 and weights[2].shape == (8, 16 - k)
        assert all(w.dtype == torch.float64 for w in weights)
        if k == 1:
            first = torch.where(gram.diagonal() == 0)[0][0]
            assert torch.equal(weights[0], params[0][torch.arange(16) != first])
    print("CPU merge OK")


@torch.no_grad()
def check_blocks():
    model, windows = tiny_opt()
    x = windows[:1]
    zero, _, _ = compress_opt(model, windows, 0)
    assert torch.equal(zero(x).logits, model(x).logits)
    one, _, _ = compress_opt(model, windows, 8, first_only=True)
    both, _, outputs = compress_opt(model, windows, 8)
    assert model.model.decoder.layers[0].fc1.out_features == 16
    assert torch.isfinite(both(x).logits).all()
    second = one.model.decoder.layers[1]
    params = (*second.fc1.parameters(), *second.fc2.parameters())
    expected, _ = merge_mlp(params, collect_gram(one, 1, windows), 8)
    assert all(torch.equal(a, b) for a, b in zip(expected[2:], outputs[1]))
    print("CPU blocks OK")


@torch.no_grad()
def check_controls():
    W = torch.eye(4)
    b = torch.arange(4)
    params = W, b, torch.diag(torch.tensor([0., 2., 1., 1.])), b
    gram = torch.diag(torch.tensor([1., 1., 2., 0., 1.], dtype=torch.float64))
    for k, expected in [(1, [0, 1, 2]), (3, [1])]:
        weights, _ = drop_mlp(params, gram, k)
        assert torch.equal(weights[0], W[expected]) and torch.equal(weights[3], b)
    x = torch.tensor(1 + 2**-11 + 2**-30, dtype=torch.float64)
    assert stored_half(x).item() == 1 + 2**-10 and x.float().half().item() == 1
    model, windows = tiny_opt()
    control, _, _ = compress_opt(model, windows, 8, drop_mlp)
    assert torch.isfinite(control(windows[:1]).logits).all()
    merged, _, pairs = compress_opt(model, windows, 8)
    first = merged.model.decoder.layers[0].fc1.weight.clone()
    round_outputs(merged, pairs)
    assert torch.equal(merged.model.decoder.layers[0].fc1.weight, first)
    for layer, pair in zip(merged.model.decoder.layers, pairs, strict=True):
        for p, original in zip(layer.fc2.parameters(), pair, strict=True):
            assert p.dtype == torch.float32 and torch.equal(p, stored_half(original))
    print("CPU controls OK")


def check_curve():
    def p(full, half, plain):
        return {"sizes": {"S": 1}, "merge32": {"L": full, "ppl": math.exp(full)},
                "merge16": {"L": half, "ppl": math.exp(half)},
                "drop": {"L": plain, "ppl": math.exp(plain)}}

    sample = summarize({0: p(1, 1, 1), 1: p(3, 3, 2), 2: p(2, 2, 5)}, {"a": 2})
    assert sample["worse_than_drop"] == [1]
    assert sample["decreases"] == [(1, 2)]

    calls = []

    def measure(k):
        calls.append(k)
        return {"merge32": {"L": k}}

    points = bisect_curve(16, {"a": 0, "b": 7, "c": 16}, measure)
    assert {0, 1, 7, 8, 16} <= points.keys() and len(calls) == len(points)

    def score(model, windows):
        N = windows.numel() - len(windows)
        L = sum(window_nll(model, w) for w in windows) / N
        return dict(L=L, N=N, ppl=math.exp(L))

    model, windows = tiny_opt()
    stop = torch.randint(3, 32, (1, 12))
    L0 = score(model, stop)["L"]
    rows = []
    summary = experiment(model, windows, stop, {"test": math.inf}, L0, 8, rows.append, score)
    assert rows[0]["kind"] == "probe" and rows[-1] == summary
    assert len(rows) == len(summary["curve"]) + 2
    for row in rows[1:-1]:
        assert row["sizes"]["S"] == 1024 - 32 * row["k"]
        assert all(row[name]["N"] == 11 for name in ("merge32", "merge16", "drop"))
    assert json.dumps(rows, allow_nan=False)
    assert summary["best_measured"]["merge32"]["test"]["k"] == 16
    print("CPU curve OK")
