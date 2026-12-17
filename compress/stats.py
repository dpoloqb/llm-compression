from contextlib import ExitStack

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


PROJECTIONS = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj',
               'self_attn.out_proj', 'fc1', 'fc2')


@torch.no_grad()
def collect_moments(model, index, windows):
    assert not model.training and model.config.do_layer_norm_before
    assert model.config.activation_function == 'relu' and windows.ndim == 2 and windows.numel()
    decoder = model.model.decoder
    layer = decoder.layers[index]
    moments, counts = {}, {}
    q, k, v, *rest = PROJECTIONS

    def hook(name):
        def collect(module, args):
            x = args[0].flatten(0, -2).T
            assert x.shape == (module.in_features, windows.shape[1]) and x.dtype == torch.float32
            value = second_moment(x)
            if name in moments:
                moments[name].add_(value)
            else:
                moments[name] = value
            counts[name] += 1
        return collect

    with ExitStack() as stack:
        for name in (q, *rest):
            counts[name] = 0
            stack.enter_context(layer.get_submodule(name).register_forward_pre_hook(hook(name)))
        for window in windows:
            decoder(input_ids=window.to(model.device)[None], use_cache=False)
    assert set(counts.values()) == {len(windows)}
    for C in moments.values():
        C.div_(len(windows))
        assert torch.isfinite(C).all()
        torch.testing.assert_close(C, C.T, atol=1e-9, rtol=1e-9)
    moments[k] = moments[v] = moments[q]
    return moments


def input_probe(layer, moments):
    offsets = {}
    for key in ('self_attn_layer_norm', 'final_layer_norm'):
        norm = layer.get_submodule(key)
        offsets[key] = (norm.bias.double()/norm.weight.double()).sum().item() if norm.weight.all() else None
    spectra = {key: torch.linalg.eigvalsh(C).tolist() for key, C in moments.items()
               if key not in PROJECTIONS[1:3]}
    return dict(c0=offsets, spectra=spectra)
