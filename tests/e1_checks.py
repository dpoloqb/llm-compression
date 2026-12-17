import torch

from compress.stats import activation_gram, damp_gram
from compress.branch_a import neuron_prices, merge_neuron, prune_neurons
from compress.branch_b import output_spectrum, output_factors, pifa


def check_single_merges(X, W1, b1, W2, b2, H, Y, gram, damping):
    conditions = []
    max_errors = []
    for lam in (0.0, damping):
        gram_single, mu_single = damp_gram(gram, lam)
        conditions.append(torch.linalg.cond(gram_single))
        print(f"λ = {lam}, число обусловленности: {conditions[-1].item():.6g}")
        gram_inv = torch.linalg.inv(gram_single)
        prices = neuron_prices(W2, gram_inv)
        errors = []
        for j in range(W2.shape[1]):
            W2_merged, b2_merged, t_neurons, t_const, keep = merge_neuron(W2, b2, gram_inv, j)
            Y_merged = W2_merged @ H[keep] + b2_merged[:, None]
            E = (Y_merged - Y).square().sum(dim=0).mean()
            penalty = mu_single * W2[:, j].square().sum() * (1 + t_neurons.square().sum() + t_const.square())
            errors.append((prices[j] - E - penalty).abs())
        max_errors.append(torch.stack(errors).max())
        print(f"Максимальное расхождение цены и ошибки со штрафом: {max_errors[-1].item():.3e}")

    dead = 0
    W1_dead = W1.clone()
    b1_dead = b1.clone()
    W1_dead[dead] = 0
    b1_dead[dead] = -1
    H_dead = torch.nn.functional.relu(W1_dead @ X + b1_dead[:, None])
    Y_dead = W2 @ H_dead + b2[:, None]
    gram_dead_mu, mu_dead = damp_gram(activation_gram(H_dead), damping)
    conditions.append(torch.linalg.cond(gram_dead_mu))
    print(f"Мёртвый нейрон, число обусловленности: {conditions[-1].item():.6g}")
    inv_dead = torch.linalg.inv(gram_dead_mu)
    price_dead = neuron_prices(W2, inv_dead)[dead]
    W2_dead, b2_dead, t_dead, t_const_dead, keep_dead = merge_neuron(W2, b2, inv_dead, dead)
    Y_dead_merged = W2_dead @ H_dead[keep_dead] + b2_dead[:, None]
    E_dead = (Y_dead_merged - Y_dead).square().sum(dim=0).mean()
    price_error_dead = (price_dead - mu_dead * W2[:, dead].square().sum()).abs()
    max_errors.append(torch.stack((price_error_dead, t_dead.abs().max(), t_const_dead.abs(), E_dead)).max())
    print(f"Мёртвый нейрон, максимальное отклонение цены, коэффициентов и ошибки: {max_errors[-1].item():.3e}")
    return torch.stack(conditions).max(), torch.stack(max_errors).max()


def check_chain(X, W1, b1, W2, b2, Y, gram, lam, steps):
    G, mu = damp_gram(gram, lam)
    W1_new, b1_new, W2_new, b2_new, remaining, total, updated = prune_neurons(W1, b1, W2, b2, G, steps)
    width = W1.shape[0] - steps
    assert remaining.unique().numel() == width and W1_new.shape == (width, X.shape[0])
    assert b1_new.shape == (width,) and W2_new.shape == (Y.shape[0], width) and b2_new.shape == b2.shape
    indices = torch.cat((remaining, remaining.new_tensor([W1.shape[0]])))
    subgram = G[indices][:, indices]
    initial_condition = torch.linalg.cond(G)
    final_condition = torch.linalg.cond(subgram)
    kappa = torch.maximum(initial_condition, final_condition)
    inverse_error = (updated - torch.linalg.inv(subgram)).abs().max()
    H_new = torch.nn.functional.relu(W1_new @ X + b1_new[:, None])
    E = (W2_new @ H_new + b2_new[:, None] - Y).square().sum(dim=0).mean()
    padded = torch.zeros_like(W2)
    padded[:, remaining] = W2_new
    penalty = mu * ((padded - W2).square().sum() + (b2_new - b2).square().sum())
    price_error = (total - E - penalty).abs()
    print(f'λ={lam}, κ до: {initial_condition:.6g}, κ после: {final_condition:.6g}, обратная: {inverse_error:.3e}, сумма цен: {price_error:.3e}')
    return kappa, inverse_error, price_error


def check_projection(W, inputs, C, lam):
    tau_sq, Q, mu = output_spectrum(W, C, lam)
    assert (tau_sq[:-1] >= tau_sq[1:]).all()
    errors = []
    for r in range(min(W.shape) + 1):
        A, B = output_factors(W, Q, r)
        assert A.shape == (W.shape[0], r) and B.shape == (r, W.shape[1])
        D = W - A @ B
        E = (D @ inputs).square().sum(dim=0).mean()
        trace_error = (E - torch.trace(D @ C @ D.T)).abs()
        tail_error = (tau_sq[r:].sum() - E - mu * D.square().sum()).abs()
        errors.append(torch.stack((trace_error, tail_error)))
    trace_max, tail_max = torch.stack(errors).amax(dim=0)
    full_error = D.abs().max()
    print(f'λ={lam}, след: {trace_max:.3e}, хвост: {tail_max:.3e}, полный ранг: {full_error:.3e}')
    return torch.stack((trace_max, tail_max, full_error)).max(), Q


def check_pifa(A, B):
    J, W_p, C_p = pifa(A, B)
    m, r = A.shape
    n = B.shape[1]
    assert J.unique().numel() == r and W_p.shape == (r, n) and C_p.shape == (m - r, r)
    P, L, U = torch.linalg.lu(A)
    assert torch.allclose(A[J], (L @ U)[:r], atol=1e-12, rtol=0)
    kappa = torch.linalg.cond(A[J])
    print(f'Обусловленность опорной матрицы: {kappa:.6g}')
    assert kappa <= 1e5
    other = ~torch.isin(torch.arange(m, device=A.device), J)
    reference = A @ B
    restored = torch.empty_like(reference)
    restored[J] = W_p
    restored[other] = C_p @ W_p
    error = (restored - reference).abs().max() / reference.abs().max()
    size = W_p.numel() + C_p.numel()
    print(f'Ранг {r}, отклонение: {error:.3e}, элементов: {size}, номеров: {J.numel()}')
    return error, size == r * (m + n - r) and J.numel() == r
