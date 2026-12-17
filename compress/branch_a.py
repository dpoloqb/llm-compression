import torch

from compress.stats import damp_gram

DAMPING = 0.01


def neuron_prices(W2, gram_inv):
    return W2.square().sum(dim=0) / gram_inv.diagonal()[:-1]


def merge_neuron(W2, b2, gram_inv, j):
    keep = torch.arange(W2.shape[1], device=W2.device) != j
    inv_jj = gram_inv[j, j]
    t_neurons = -gram_inv[:-1, j][keep] / inv_jj
    t_const = -gram_inv[-1, j] / inv_jj
    c_j = W2[:, j]
    W2_merged = W2[:, keep] + c_j[:, None] * t_neurons
    b2_merged = b2 + t_const * c_j
    return W2_merged, b2_merged, t_neurons, t_const, keep


def update_inverse(gram_inv, j):
    keep = torch.arange(gram_inv.shape[0], device=gram_inv.device) != j
    correction = torch.outer(gram_inv[keep, j], gram_inv[j, keep]) / gram_inv[j, j]
    return gram_inv[keep][:, keep] - correction


def prune_neurons(W1, b1, W2, b2, gram_mu, steps):
    gram_inv = torch.linalg.inv(gram_mu)
    remaining = torch.arange(W1.shape[0], device=W1.device)
    total = gram_mu.new_zeros(())
    for _ in range(steps):
        prices = neuron_prices(W2, gram_inv)
        j = prices.argmin()
        total = total + prices[j]
        W2, b2, _, _, keep = merge_neuron(W2, b2, gram_inv, j)
        remaining = remaining[keep]
        gram_inv = update_inverse(gram_inv, j)
    return W1[remaining], b1[remaining], W2, b2, remaining, total, gram_inv


def verify_merge(W2, b2, gram, M, mu, J, weights, total, inverse):
    direct = torch.linalg.inv(M[J][:, J])
    repeat = torch.linalg.inv(M[J][:, J])
    identical = torch.equal(direct.view(torch.int64), repeat.view(torch.int64))
    C = torch.cat((W2, b2[:, None]), dim=1)
    merged = torch.cat((weights[2], weights[3][:, None]), dim=1)
    delta = torch.zeros_like(C)
    delta[:, J] = merged
    delta -= C
    cost = torch.trace(delta @ gram @ delta.T) + mu * delta.square().sum()
    errors = {
        "relative_inverse": ((inverse - direct).abs().max() / direct.abs().max()).item(),
        "weights": (merged - C @ M[:, J] @ direct).abs().max().item(),
        "cost": (total - cost).abs().item(),
    }
    weight_scale = merged.abs().max().item() or 1.0
    assert errors["relative_inverse"] <= 1e-9, errors
    assert errors["weights"] <= 1e-9 * weight_scale, errors
    assert errors["cost"] <= 1e-9 * max(1.0, abs(cost.item())), errors
    return dict(errors, mu=mu.item(), scale=direct.abs().max().item(), identical=identical,
                weight_scale=weight_scale, cost_reference=cost.item())


def merge_mlp(params, gram, k, verify=False):
    W1, b1, W2, b2 = (p.double() for p in params)
    assert isinstance(k, int) and 0 <= k <= len(b1)
    M, mu = damp_gram(gram, DAMPING)
    dead = torch.where(gram.diagonal()[:-1] == 0)[0]
    removed = dead[:k]
    mask = torch.ones_like(gram.diagonal(), dtype=torch.bool)
    mask[removed] = False
    active = torch.where(mask[:-1])[0]
    A, a, B, b, keep, total, inverse = prune_neurons(
        W1[active], b1[active], W2[:, active], b2, M[mask][:, mask], k - len(removed)
    )
    weights = (A, a, B, b)
    info = {"dead": len(dead)}
    if verify:
        J = torch.cat((active[keep], active.new_tensor([len(b1)])))
        total = total + mu * W2[:, removed].square().sum()
        info.update(verify_merge(W2, b2, gram, M, mu, J, weights, total, inverse))
    return weights, info


def drop_mlp(params, gram, k, verify=False):
    W1, b1, W2, b2 = (p.double() for p in params)
    assert isinstance(k, int) and 0 <= k <= len(b1)
    diag = gram.diagonal()[:-1]
    dead = torch.where(diag == 0)[0]
    live = torch.where(diag != 0)[0]
    scores = W2.square().sum(dim=0) * diag
    order = torch.cat((dead, live[scores[live].argsort(stable=True)]))
    keep = torch.ones_like(diag, dtype=torch.bool)
    keep[order[:k]] = False
    return (W1[keep], b1[keep], W2[:, keep], b2), {"dead": len(dead)}
