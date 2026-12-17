import torch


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


def second_moment(inputs):
    inputs = inputs.to(dtype=torch.float64)
    return inputs @ inputs.T / inputs.shape[1]
