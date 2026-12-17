import torch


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
