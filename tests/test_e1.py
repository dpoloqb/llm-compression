import pytest
import torch

from compress.stats import activation_gram, damp_gram, second_moment
from compress.branch_a import neuron_prices, merge_neuron
from compress.branch_b import output_spectrum, output_factors
from tests.e1_checks import check_single_merges, check_chain, check_projection, check_pifa


@pytest.fixture(scope="module")
def stand():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    N = 100_000
    n_in, n_hidden, n_out = 16, 48, 24
    data_gen = torch.Generator(device=device).manual_seed(0)
    param_gen = torch.Generator(device=device).manual_seed(1)

    X = (torch.randn(N, n_in, generator=data_gen, device=device, dtype=torch.float64) + 0.5).T
    W1 = torch.randn(n_hidden, n_in, generator=param_gen, device=device, dtype=torch.float64) / n_in**0.5
    b1 = torch.randn(n_hidden, generator=param_gen, device=device, dtype=torch.float64) * 0.1
    W2 = torch.randn(n_out, n_hidden, generator=param_gen, device=device, dtype=torch.float64) / n_hidden**0.5
    b2 = torch.randn(n_out, generator=param_gen, device=device, dtype=torch.float64) * 0.1

    H = torch.nn.functional.relu(W1 @ X + b1[:, None])
    Y = W2 @ H + b2[:, None]
    return X, W1, b1, W2, b2, H, Y


def test_initialization(stand):
    X, _, _, _, _, H, Y = stand
    N, n_in, n_hidden, n_out = 100_000, 16, 48, 24
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    assert (X.shape, H.shape, Y.shape) == ((n_in, N), (n_hidden, N), (n_out, N)) and all(t.dtype == torch.float64 and t.device == device for t in (X, H, Y))


def test_gram(stand):
    H = stand[5]
    damping = 0.01
    gram = activation_gram(H)
    gram_mu, mu = damp_gram(gram, damping)
    expected_mu = damping * (H.square().mean(dim=1).sum() + 1) / (H.shape[0] + 1)
    expected_shift = expected_mu * torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    assert all(torch.allclose(actual, expected, atol=1e-12, rtol=0) for actual, expected in ((gram, gram.T), (gram[-1, -1], torch.ones_like(mu)), (mu, expected_mu), (gram_mu - gram, expected_shift)))

    torch.testing.assert_close(gram[:-1, :-1], second_moment(H), atol=1e-12, rtol=0)


def test_exact_merge(stand):
    X, W1, b1, W2, b2, _, _ = stand
    damping = 0.01
    j, k, alpha = 1, 0, 2.0
    keep = torch.arange(W1.shape[0], device=W1.device) != j
    W1_copy = W1.clone()
    b1_copy = b1.clone()
    W1_copy[j] = alpha * W1_copy[k]
    b1_copy[j] = alpha * b1_copy[k]

    new_gen = torch.Generator(device=X.device).manual_seed(2)
    X_new = (torch.randn(1024, X.shape[0], generator=new_gen, dtype=X.dtype, device=X.device) + 0.5).T
    H_new_copy = torch.nn.functional.relu(W1_copy @ X_new + b1_copy[:, None])
    Y_new_copy = W2 @ H_new_copy + b2[:, None]
    c_j = W2[:, j]
    W2_exact = W2.clone()
    W2_exact[:, k] += alpha * c_j
    H_new_exact = torch.nn.functional.relu(W1_copy[keep] @ X_new + b1_copy[keep][:, None])
    Y_new_exact = W2_exact[:, keep] @ H_new_exact + b2[:, None]

    H_copy = torch.nn.functional.relu(W1_copy @ X + b1_copy[:, None])
    ones = torch.ones((H_copy.shape[1], 1), dtype=H_copy.dtype, device=H_copy.device)
    features = torch.cat((H_copy[keep].T, ones), dim=1)
    if torch.linalg.matrix_rank(features) != features.shape[1]:
        raise ValueError("Столбцы таблицы для МНК линейно зависимы: коэффициенты не единственны.")
    t_lstsq = torch.linalg.lstsq(features, H_copy[j]).solution
    t_expected = torch.zeros_like(t_lstsq)
    t_expected[k] = alpha

    gram_copy_mu, mu_copy = damp_gram(activation_gram(H_copy), damping)
    condition = torch.linalg.cond(gram_copy_mu)
    print(f"Число обусловленности матрицы с демпфированием: {condition.item():.6g}")
    inv_copy = torch.linalg.inv(gram_copy_mu)
    inv_jj = inv_copy[j, j]
    t_neurons = -inv_copy[:-1, j][keep] / inv_jj
    t_const = -inv_copy[-1, j] / inv_jj
    c_j_norm_sq = c_j.square().sum()
    delta_mu = c_j_norm_sq / inv_jj
    W2_damped = W2[:, keep] + c_j[:, None] * t_neurons
    b2_damped = b2 + t_const * c_j
    Y_copy = W2 @ H_copy + b2[:, None]
    Y_damped = W2_damped @ H_copy[keep] + b2_damped[:, None]
    E = (Y_damped - Y_copy).square().sum(dim=0).mean()
    penalty = mu_copy * c_j_norm_sq * (1 + t_neurons.square().sum() + t_const.square())
    assert torch.allclose(neuron_prices(W2, inv_copy)[j], delta_mu, atol=1e-12, rtol=0)
    W_out, b_out, t_out, const_out, mask = merge_neuron(W2, b2, inv_copy, j)
    assert torch.equal(mask, keep)
    for actual, expected in ((W_out, W2_damped), (b_out, b2_damped), (t_out, t_neurons), (const_out, t_const)):
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)
    assert (Y_new_exact - Y_new_copy).abs().max() <= 1e-12 * Y_new_copy.abs().max() and (t_lstsq - t_expected).abs().max() <= 1e-9 and (delta_mu - E - penalty).abs() <= 1e-9 and condition <= 1e5


def test_single_merges(stand):
    gram = activation_gram(stand[5])
    condition, error = check_single_merges(*stand, gram, 0.01)
    assert condition <= 1e5 and error <= 1e-9


@pytest.mark.parametrize("lam", [0.0, 0.01])
def test_chain(stand, lam):
    X, W1, b1, W2, b2, H, Y = stand
    condition, inverse_error, price_error = check_chain(
        X, W1, b1, W2, b2, Y, activation_gram(H), lam, 24
    )
    assert condition <= 1e5 and inverse_error <= 1e-9 and price_error <= 1e-9


@pytest.mark.parametrize("lam", [0.0, 0.01])
def test_projection(stand, lam):
    W2, H = stand[3], stand[5]
    error, _ = check_projection(W2, H, second_moment(H), lam)
    assert error <= 1e-9


def test_pifa(stand):
    W2, H = stand[3], stand[5]
    _, Q, _ = output_spectrum(W2, second_moment(H), 0.0)
    error, size_ok = check_pifa(*output_factors(W2, Q, 12))
    assert error <= 1e-12 and size_ok
