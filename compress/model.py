import torch

from .merge import activation_gram, prune_neurons


def collect_gram(decoder, fc2, windows):
    """Вход fc2 — активации после ReLU. Все окна одинаковой длины."""
    width = fc2.in_features
    gram = fc2.weight.new_zeros((width + 1, width + 1), dtype=torch.float64)

    def collect(module, args):
        H = args[0].reshape(-1, width).T
        gram.add_(activation_gram(H))

    with fc2.register_forward_pre_hook(collect):
        for window in windows:
            decoder(input_ids=window.to(gram.device)[None], use_cache=False)
    return gram / len(windows)


def linear32(weight, bias):
    rows, cols = weight.shape
    layer = torch.nn.Linear(cols, rows, device=weight.device, dtype=torch.float32)
    layer.weight.copy_(weight)
    layer.bias.copy_(bias)
    return layer.eval()


@torch.no_grad()
def compress_opt(model, windows, k):
    """Сузить каждый MLP на k нейронов в самой модели."""
    if not 0 <= k < model.config.ffn_dim:
        raise ValueError("После удаления должен остаться хотя бы один нейрон")
    if k == 0:
        return model
    if windows.ndim != 2 or not windows.numel():
        raise ValueError("Нужны непустые калибровочные окна")

    model.eval()
    decoder = model.model.decoder
    for block in decoder.layers:
        # Предыдущие блоки уже сжаты, поэтому статистику собираем по очереди.
        gram = collect_gram(decoder, block.fc2, windows)
        W1, b1, W2, b2 = prune_neurons(
            block.fc1.weight, block.fc1.bias, block.fc2.weight, block.fc2.bias, gram, k
        )
        block.fc1 = linear32(W1, b1)
        block.fc2 = linear32(W2, b2)
    model.config.ffn_dim -= k
    return model
