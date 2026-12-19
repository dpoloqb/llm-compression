"""Удаление нейронов со слиянием. Один столбец H — один пример."""

import torch

DAMPING = 0.01


def activation_gram(H):
    n_examples = H.shape[1]
    H = H.to(dtype=torch.float64)
    ones = torch.ones((1, n_examples), dtype=H.dtype, device=H.device)
    A_tilde = torch.cat((H, ones), dim=0)
    return A_tilde @ A_tilde.T / n_examples


def damp_gram(gram, damping):
    mu = damping * gram.diagonal().mean()
    identity = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    return gram + mu * identity, mu


def neuron_prices(W2, gram_inv):
    # Последняя координата — константа для смещения, не нейрон.
    return W2.square().sum(dim=0) / gram_inv.diagonal()[:-1]


def merge_neuron(W2, b2, gram_inv, j):
    keep = torch.arange(W2.shape[1], device=W2.device) != j
    inv_jj = gram_inv[j, j]
    t_neurons = -gram_inv[:-1, j][keep] / inv_jj
    t_const = -gram_inv[-1, j] / inv_jj
    c_j = W2[:, j]
    W2_merged = W2[:, keep] + c_j[:, None] * t_neurons
    b2_merged = b2 + t_const * c_j
    return W2_merged, b2_merged, keep


def update_inverse(gram_inv, j):
    keep = torch.arange(gram_inv.shape[0], device=gram_inv.device) != j
    correction = torch.outer(gram_inv[keep, j], gram_inv[j, keep]) / gram_inv[j, j]
    return gram_inv[keep][:, keep] - correction


@torch.no_grad()
def prune_neurons(W1, b1, W2, b2, gram, steps, damping=DAMPING):
    """Удалить steps нейронов из W2 @ ReLU(W1 @ x + b1) + b2."""
    if not 0 <= steps <= len(b1):
        raise ValueError("Число удалений должно быть от 0 до ширины слоя")
    if steps == 0:
        return W1, b1, W2, b2

    W2, b2 = W2.double(), b2.double()
    gram_mu, _ = damp_gram(gram.double(), damping)
    gram_inv = torch.linalg.inv(gram_mu)
    remaining = torch.arange(W1.shape[0], device=W1.device)
    for _ in range(steps):
        j = neuron_prices(W2, gram_inv).argmin()
        W2, b2, keep = merge_neuron(W2, b2, gram_inv, j)
        remaining = remaining[keep]
        gram_inv = update_inverse(gram_inv, j)

    # Активации оставшихся нейронов не меняются: строки можно выбрать в конце.
    return W1[remaining], b1[remaining], W2, b2
