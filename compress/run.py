import json
import math
import subprocess
from datetime import datetime
from pathlib import Path
from time import perf_counter

import torch

from compress.alloc import bisect_curve, rank_grid, summarize
from compress.branch_a import DAMPING, drop_mlp
from compress.data import calib_indices, load_windows
from compress.evaluate import evaluate, window_nll
from compress.model import compress_opt, compress_pifa, count_sizes, load_model, setup, to_fp32
from compress.precision import round_outputs, round_pifa


def experiment(model, calib, stop, limits, L0, probe_k, emit, score=evaluate):
    device = next(model.parameters()).device
    S0 = count_sizes(model)["S"]

    def clock():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return perf_counter()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = clock()
    probe, info, _ = compress_opt(model, calib, probe_k, first_only=True)
    seconds = clock() - start
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    t = clock()
    window_nll(model, stop[0])
    window_seconds = clock() - t
    sizes = count_sizes(probe)
    emit(dict(kind="probe", k=probe_k, sizes=sizes, ratio=S0 / sizes["S"],
              details=info, seconds=seconds, peak_bytes=peak, window_seconds=window_seconds))
    del probe

    def measure(k):
        start = clock()
        merged, details, pairs = compress_opt(model, calib, k)
        sizes = count_sizes(merged)
        t = clock()
        full = score(merged, stop)
        score_seconds = clock() - t
        round_outputs(merged, pairs)
        half = score(merged, stop)
        control, plain_details, _ = compress_opt(model, calib, k, drop_mlp)
        assert count_sizes(control) == sizes
        plain = score(control, stop)
        metrics = dict(merge32=full, merge16=half, drop=plain)
        assert all(math.isfinite(m["L"]) for m in metrics.values())
        if k == 0:
            assert all(m["L"] == L0 for m in metrics.values()), metrics
        point = dict(kind="point", k=k, sizes=sizes, ratio=S0 / sizes["S"],
                     seconds=clock() - start, score_seconds=score_seconds,
                     merge_blocks=details, drop_blocks=plain_details, **metrics)
        emit(point)
        return point

    points = bisect_curve(model.config.ffn_dim, limits, measure)
    summary = summarize(points, limits)
    emit(summary)
    return summary


def run_stage(stage, callback, damping):
    config = json.loads(Path(f"configs/{stage}.yaml").read_text())
    base = json.loads(Path("results/e0.jsonl").read_text().splitlines()[-1])
    device, env = setup()
    assert device.type == "cuda" and env == base["env"], env
    assert base["model"] == "facebook/opt-125m"
    limits = {eps: base["L_limit"][eps] for eps in config["eps"]}
    assert limits
    meta = dict(stage=stage, started=datetime.now().isoformat(), env=env,
                model=base["model"], config=config, limits=limits, L0=base["stop"]["L"],
                seed=0, calibration=128, damping=damping, attention="eager", batch=1,
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])))

    def emit(row):
        with Path(f"results/{stage}.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps({**meta, **row}, allow_nan=False) + "\n")

    original, tok = load_model(base["model"], torch.float16, device)
    assert all(p.dtype == torch.float16 for p in original.parameters())
    cfg = original.config
    assert (cfg.num_hidden_layers, cfg.hidden_size, cfg.ffn_dim) == (12, 768, 3072)
    assert cfg.do_layer_norm_before and cfg.activation_function == "relu"
    assert count_sizes(original) == base["sizes"]
    windows = load_windows(tok)
    train, stop = windows["train"], windows["stop"]
    assert train.shape[1] == stop.shape[1] == 2048 and len(train) >= 128
    assert len(stop) * 2047 == base["stop"]["N"]
    calib = train[calib_indices(len(train), seed=0)]
    return callback(to_fp32(original), calib, stop, limits, meta["L0"], emit, config)


def run_e2():
    def run(model, calib, stop, limits, L0, emit, config):
        return experiment(model, calib, stop, limits, L0, config["probe_k"], emit)

    return run_stage("e2", run, DAMPING)


def summary_b(points, limits):
    order = sorted(points)
    best = {}
    for key in ('data32', 'data16', 'plain'):
        best[key] = {}
        for eps, limit in limits.items():
            k = max(i for i in order if points[i][key] is not None and points[i][key]['L'] <= limit)
            best[key][eps] = dict(k=k, S=points[k]['sizes']['S'])
    curve = [dict(k=i, S=points[i]['sizes']['S'],
                  **{key: points[i][key]['ppl'] if points[i][key] else None for key in best})
             for i in order]
    decreases = [(i, j) for i, j in zip(order, order[1:])
                 if points[i]['data32']['L'] > points[j]['data32']['L']]
    failed = [i for i in order if i and points[i]['data32']['L'] >= points[i]['plain']['L']]
    return dict(kind='summary', scope='data32_bisection_points_only', best_measured=best,
                curve=curve, decreases=decreases, not_better_than_plain=failed,
                unavailable16=[i for i in order if points[i]['data16'] is None])


def experiment_b(model, calib, stop, limits, L0, emit, config, score=evaluate):
    S0 = count_sizes(model)['S']
    grid = rank_grid(model.config.hidden_size, model.config.ffn_dim)
    probe = True

    def measure(k):
        nonlocal probe
        start = perf_counter()
        f, attention, mlp = grid[k]
        if k:
            try:
                net, control, pairs, info = compress_pifa(model, calib, attention, mlp, probe)
            except AssertionError as exc:
                emit(dict(kind='failure', k=k, error=str(exc)))
                raise
            probe = False
        else:
            net, info = model, dict(indices=0)
        sizes = count_sizes(net)
        if net.device.type == 'cuda':
            torch.cuda.synchronize(net.device)
        t = perf_counter()
        full = score(net, stop)
        score_seconds = perf_counter() - t
        if k:
            plain = score(control, stop)
            half = score(net, stop) if round_pifa(pairs) else None
        else:
            assert full['L'] == L0, full
            half = plain = full
        assert all(math.isfinite(x['L']) for x in (full, half, plain) if x is not None)
        point = dict(kind='point', k=k, fraction=str(f), attention_rank=attention, mlp_rank=mlp,
                     sizes=sizes, ratio=S0/sizes['S'], seconds=perf_counter()-start,
                     score_seconds=score_seconds, finite16=half is not None,
                     data32=full, data16=half, plain=plain, **info)
        emit(point)
        return point

    points = bisect_curve(len(grid)-1, limits, measure, metric='data32')
    summary = summary_b(points, limits)
    emit(summary)
    return summary


def run_e3():
    return run_stage('e3', experiment_b, 0)


if __name__ == "__main__":
    result = run_e2()
    print(result)
    assert not result["worse_than_drop"], result["worse_than_drop"]
