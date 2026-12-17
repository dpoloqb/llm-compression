import torch

from .stats import damp_gram


def output_spectrum(W, C, damping):
    C_mu, mu = damp_gram(C, damping)
    M = W @ C_mu @ W.T
    tau_sq, Q = torch.linalg.eigh(M)
    return tau_sq.flip(0), Q.flip(1), mu


def output_factors(W, Q, r):
    A = Q[:, :r]
    return A, A.T @ W


def pifa(A, B):
    m, r = A.shape
    P, _, _ = torch.linalg.lu(A)
    J = P[:, :r].argmax(dim=0)
    other = torch.ones(m, dtype=torch.bool, device=A.device)
    other[J] = False
    W_p = A[J] @ B
    C_p = A[other] @ torch.linalg.inv(A[J])
    return J, W_p, C_p


def layer_error(D, C):
    return torch.trace(D @ C @ D.T)


@torch.no_grad()
def factorize(weight, C, r, plain=False, verify=False, diagnostics=None):
    W = weight.double()
    m, n = W.shape
    metric = torch.eye(n, dtype=W.dtype, device=W.device) if plain else C
    tau_sq, Q, _ = output_spectrum(W, metric, 0)
    if verify:
        again = output_spectrum(W, metric, 0)
        for a, b in zip((tau_sq, Q), again[:2]):
            assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
        torch.testing.assert_close(Q @ Q.T @ W, W, atol=1e-9, rtol=1e-9)
    A, B = output_factors(W, Q, r)
    assert A.shape == (m, r) and B.shape == (r, n)
    projected = A @ B
    D = W - projected
    error = layer_error(D, metric)
    J, W_p, C_p = pifa(A, B)
    other = torch.ones(m, dtype=torch.bool, device=W.device)
    other[J] = False
    restored = C_p @ W_p

    def residuals():
        return dict(condition=torch.linalg.cond(A[J]).item(), trace=tau_sq.sum().item(),
                    tail_gap=(error - tau_sq[r:].sum()).abs().item(),
                    pifa_gap=(restored - projected[other]).abs().max().item())

    if diagnostics is not None or verify:
        if diagnostics is None:
            diagnostics = {}
        diagnostics.update(residuals())
        if verify:
            print(tau_sq.sum().item(), diagnostics['tail_gap'])
        assert diagnostics['condition'] < float('inf'), diagnostics
    try:
        torch.testing.assert_close(error, tau_sq[r:].sum(), atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(W_p, projected[J], atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(restored, projected[other], atol=1e-9, rtol=1e-9)
    except AssertionError as exc:
        raise AssertionError(f'{m=} {n=} {r=} {plain=} {diagnostics or residuals()}: {exc}') from exc
    return (J, W_p, C_p), layer_error(D, C) if plain else error


class PifaLinear(torch.nn.Module):
    def __init__(self, factors, bias):
        super().__init__()
        J, W_p, C_p = factors
        self.W_p = torch.nn.Parameter(W_p.float(), requires_grad=False)
        self.C_p = torch.nn.Parameter(C_p.float(), requires_grad=False)
        self.bias = torch.nn.Parameter(bias.detach().clone(), requires_grad=False)
        self.register_buffer('J', J)
        other = torch.ones_like(bias, dtype=torch.bool)
        other[J] = False
        indices = torch.cat((J, other.nonzero().flatten()))
        self.register_buffer('order', indices.argsort(), persistent=False)

    def forward(self, x):
        columns = x.reshape(-1, x.shape[-1]).T
        pivots = self.W_p @ columns
        y = torch.cat((pivots, self.C_p @ pivots))[self.order] + self.bias[:, None]
        return y.T.reshape(*x.shape[:-1], -1)
