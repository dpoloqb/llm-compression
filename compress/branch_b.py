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
