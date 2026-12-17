import copy
import json
import math
from contextlib import ExitStack
from unittest.mock import patch

from compress.alloc import rank_grid
from compress.branch_b import PifaLinear, factorize, output_factors, output_spectrum
from compress.evaluate import window_nll
from compress.model import compress_pifa
from compress.precision import round_pifa, stored_half
from compress.run import experiment_b, summary_b
from compress.stats import PROJECTIONS, collect_moments, second_moment
from tests.e2_checks import tiny_opt

import numpy as np
import torch


@torch.no_grad()
def check_inputs():
    model, windows = tiny_opt()
    parts = {name: [] for name in PROJECTIONS}
    with ExitStack() as stack:
        for name in parts:
            module = model.model.decoder.layers[1].get_submodule(name)
            stack.enter_context(module.register_forward_pre_hook(
                lambda m, args, key=name: parts[key].append(args[0].reshape(-1, m.in_features))))
        for window in windows:
            model(window[None], use_cache=False)
    moments = collect_moments(model, 1, windows)
    for name in parts:
        expected = second_moment(torch.cat(parts[name]).T)
        torch.testing.assert_close(moments[name], expected, atol=1e-9, rtol=0)
    q, k, v = PROJECTIONS[:3]
    assert moments[q] is moments[k] is moments[v]
    print('CPU: шесть входов OK')


@torch.no_grad()
def check_factors():
    for f, attention, mlp in rank_grid(8, 16):
        for n, r in ((8, attention), (16, mlp)):
            root = (8+n-math.sqrt((8-n)**2 + 4*float(f)*8*n))/2
            assert r == max(1, math.floor(root))
    model, windows = tiny_opt()
    moments = collect_moments(model, 0, windows)
    for name, C in moments.items():
        W = model.model.decoder.layers[0].get_submodule(name).weight.double()
        m, n = W.shape
        r = min(m, n)//2
        diagnostics = {}
        factors, error = factorize(W, C, r, verify=True, diagnostics=diagnostics)
        assert math.isfinite(diagnostics['condition'])
        print(name, diagnostics)
        plain, baseline = factorize(W, C, r, plain=True)
        assert error <= baseline + 1e-9
        bias = torch.randn(m)
        eye = torch.eye(n)
        control = PifaLinear(plain, torch.zeros(m))(eye).T.double()
        torch.testing.assert_close((W-control).square().sum(), torch.linalg.svdvals(W)[r:].square().sum(), atol=1e-9, rtol=1e-5)
        layer = PifaLinear(factors, bias)
        assert layer.bias.data_ptr() != bias.data_ptr()
        assert sum(p.numel() for p in layer.parameters() if p.ndim == 2) == r*(m+n-r)
        x = torch.randn(2, 3, n)
        A, B = output_factors(W, output_spectrum(W, C, 0)[1], r)
        expected = x.double() @ (A @ B).T + bias
        torch.testing.assert_close(layer(x), expected.float(), atol=1e-5, rtol=1e-5)
    print('CPU: ранги, спектр, SVD и PIFA OK')


@torch.no_grad()
def check_storage():
    original, windows = tiny_opt()
    snapshot = [p.clone() for p in original.parameters()]
    model, control, pairs, info = compress_pifa(original, windows, 4, 5, probe=True)
    assert info['indices'] == 2*(4*4+2*5) and len(info['diagnostics']) == 2
    replay = copy.deepcopy(model)
    replay.model.decoder.layers[1] = original.model.decoder.layers[1]
    C = collect_moments(replay, 1, windows)[PROJECTIONS[0]]
    W = replay.model.decoder.layers[1].self_attn.q_proj.weight
    (J, W_p, C_p), _ = factorize(W, C, 4)
    q = model.model.decoder.layers[1].self_attn.q_proj
    assert torch.equal(J, q.J) and torch.equal(q.W_p, W_p.float()) and torch.equal(q.C_p, C_p.float())
    assert round_pifa(pairs)
    for module, (rows, coeff) in pairs:
        assert torch.equal(module.W_p, stored_half(rows)) and torch.equal(module.C_p, stored_half(coeff))
    for net in (model, control):
        assert torch.isfinite(net(windows[:1], use_cache=False).logits).all()
    assert all(torch.equal(a, b) for a, b in zip(snapshot, original.parameters(), strict=True))
    with np.errstate(over='ignore'):
        assert not round_pifa([(q, (torch.full_like(W_p, 1e6), C_p))])
    print('CPU: блоки и хранение OK')


def check_search():
    def score(net, windows):
        N = windows.numel() - len(windows)
        L = sum(window_nll(net, w) for w in windows)/N
        return dict(L=L, N=N, ppl=math.exp(L))

    original, windows = tiny_opt()
    stop = torch.randint(3, 32, (1, 12))
    rows = []
    L0 = score(original, stop)['L']
    summary = experiment_b(original, windows, stop, {'test': 100}, L0, rows.append, {}, score)
    assert rows[-1] == summary and json.dumps(rows, allow_nan=False)
    points = {row['k']: row for row in rows[:-1]}
    assert all('attention' not in row for row in rows)
    assert points[max(points)]['attention_rank'] == points[max(points)]['mlp_rank'] == 1
    assert len(points) == len(rows)-1 and points[0]['sizes']['S'] == 1024
    assert all(row['data32']['N'] == 11 for row in points.values())
    assert summary['best_measured']['data32']['test']['S'] == 2*(4*15+2*23)
    sizes = [row['S'] for row in summary['curve']]
    assert sizes == sorted(set(sizes), reverse=True)
    sample = copy.deepcopy(points[0])
    sample.update(data16=None, data32=dict(L=L0-1, ppl=math.exp(L0-1)), plain=dict(L=0, ppl=1))
    result = summary_b({0: points[0], 1: sample}, {'test': 100})
    assert result['not_better_than_plain'] == result['unavailable16'] == [1]
    assert result['decreases'] == [(0, 1)] and result['best_measured']['data16']['test']['k'] == 0
    def boundary_score(net, windows):
        L = int(isinstance(net.model.decoder.layers[0].fc1, PifaLinear))
        return dict(L=L, N=windows.numel()-len(windows), ppl=math.exp(L))

    rejected = []
    with patch('compress.precision.stored_half', side_effect=OverflowError):
        boundary = experiment_b(original, windows, stop, {'limit': 0}, 0, rejected.append, {}, boundary_score)
    assert boundary['best_measured']['data32']['limit']['k'] == 0
    assert 1 in boundary['unavailable16']
    assert all(not row['finite16'] and row['data16'] is None for row in rejected[1:-1])
    print('CPU: подбор и JSON OK')
