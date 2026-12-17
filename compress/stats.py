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


@torch.no_grad()
def collect_gram(model, index, windows):
    assert not model.training and model.config.do_layer_norm_before
    assert model.config.activation_function == "relu"
    assert windows.ndim == 2 and windows.numel()
    decoder = model.model.decoder
    fc2 = decoder.layers[index].fc2
    width = fc2.in_features
    gram = fc2.weight.new_zeros((width + 1, width + 1), dtype=torch.float64)
    mean = gram.new_zeros(width)

    def collect(module, args):
        H = args[0].T
        assert H.shape == (width, windows.shape[1]) and H.dtype == torch.float32
        gram.add_(activation_gram(H))
        mean.add_(H.double().mean(dim=1))

    with fc2.register_forward_pre_hook(collect):
        for window in windows:
            decoder(input_ids=window.to(gram.device)[None], use_cache=False)
    gram.div_(len(windows))
    assert torch.isfinite(gram).all() and (gram.diagonal() >= 0).all()
    assert gram[-1, -1] == 1
    torch.testing.assert_close(gram, gram.T, atol=1e-9, rtol=0)
    torch.testing.assert_close(gram[:-1, -1], mean / len(windows), atol=1e-9, rtol=0)
    return gram
