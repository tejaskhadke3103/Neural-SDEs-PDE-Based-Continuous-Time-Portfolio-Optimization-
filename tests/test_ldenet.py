"""Phase 3 checks: alpha-stable noise, Levy time scaling, chaos diagnostics and the LDE-Net model."""
import numpy as np
import pytest
from scipy import stats

from src.lde_net.chaos_embedding import cao_embedding, delay_embed, wolf_lyapunov
from src.lde_net.levy_noise import cms_stable, empirical_characteristic_function


def test_cms_alpha_two_is_gaussian():
    x = cms_stable(2.0, 200_000, np.random.default_rng(0))
    assert stats.kstest(x / np.sqrt(2.0), "norm").pvalue > 0.01
    assert np.var(x) == pytest.approx(2.0, rel=0.02)


@pytest.mark.parametrize("alpha", [1.3, 1.5, 1.8])
def test_cms_characteristic_function(alpha):
    x = cms_stable(alpha, 400_000, np.random.default_rng(1))
    u = np.array([0.25, 0.5, 1.0, 1.5])
    np.testing.assert_allclose(empirical_characteristic_function(x, u), np.exp(-np.abs(u) ** alpha), atol=6e-3)


@pytest.mark.parametrize("alpha", [1.3, 1.5, 1.8])
def test_dt_one_over_alpha_scaling_is_invariant_and_brownian_scaling_is_not(alpha):
    """Summing K increments dt^{1/alpha} L_k over [0, 1] must reproduce S_alpha(1,0,0) exactly.

    With the Brownian dt^{1/2} scaling the sum is K^{1/alpha - 1/2} S_alpha instead, which inflates the jump
    scale by 8^{1/alpha - 1/2} (about 1.41 at alpha = 1.5 for K = 8).
    """
    K, n = 8, 200_000
    rng = np.random.default_rng(2)
    L = cms_stable(alpha, (n, K), rng)
    dt = 1.0 / K
    correct = (dt ** (1.0 / alpha) * L).sum(axis=1)
    wrong = (np.sqrt(dt) * L).sum(axis=1)
    u = np.array([0.5, 1.0])
    target = np.exp(-np.abs(u) ** alpha)
    np.testing.assert_allclose(empirical_characteristic_function(correct, u), target, atol=6e-3)
    inflated = np.exp(-np.abs(u * K ** (1.0 / alpha - 0.5)) ** alpha)
    np.testing.assert_allclose(empirical_characteristic_function(wrong, u), inflated, atol=6e-3)
    assert np.all(np.abs(empirical_characteristic_function(wrong, u) - target) > 0.03)
    # Jump-size quantiles show the same distortion.
    q = np.quantile(np.abs(wrong), 0.9) / np.quantile(np.abs(correct), 0.9)
    assert q == pytest.approx(K ** (1.0 / alpha - 0.5), rel=0.03)


def test_cao_detects_low_dimensional_deterministic_signal():
    # Henon map x-component: minimum embedding dimension 2, deterministic, so E2 departs from 1.
    n = 3000
    x, y = np.zeros(n), np.zeros(n)
    x[0], y[0] = 0.1, 0.1
    for i in range(n - 1):
        x[i + 1] = 1 - 1.4 * x[i] ** 2 + y[i]
        y[i + 1] = 0.3 * x[i]
    res = cao_embedding(x[100:], max_dim=8)
    assert res.E1[2] > 0.9 and res.E1[0] < 0.7
    assert np.min(res.E2) < 0.7
    noise = cao_embedding(np.random.default_rng(0).standard_normal(3000), max_dim=8)
    assert np.all(np.abs(noise.E2 - 1.0) < 0.12)


def test_wolf_lyapunov_positive_for_chaotic_logistic_map():
    n = 4000
    x = np.empty(n)
    x[0] = 0.3
    for i in range(n - 1):
        x[i + 1] = 4.0 * x[i] * (1.0 - x[i])  # lambda = ln 2 ~ 0.693 per step
    res = wolf_lyapunov(x[100:], m=2, evolve=1)
    assert 0.3 < res.lyapunov < 1.0
    assert res.horizon == pytest.approx(1.0 / res.lyapunov)


def test_delay_embedding_shape():
    Y = delay_embed(np.arange(10.0), 3, 2)
    assert Y.shape == (6, 3)
    np.testing.assert_array_equal(Y[0], [0.0, 2.0, 4.0])


# ------------------------------------------------------------- PyTorch model
def test_ldenet_forward_backward_is_finite():
    torch = pytest.importorskip("torch")
    from src.lde_net.model import LDENet, LDENetConfig, gaussian_nll

    torch.manual_seed(0)
    for alpha in (1.3, 1.5, 2.0):
        model = LDENet(LDENetConfig(input_dim=12, horizon=4, alpha=alpha))
        x = torch.randn(64, 12)
        y = torch.randn(64, 4)
        mean, logvar, g, attn = model(x)
        loss = gaussian_nll(mean, logvar, y) + torch.nn.functional.binary_cross_entropy(model.diffusion(x), torch.zeros(64, 1))
        loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert mean.shape == (64, 4) and g.shape == (64, 1)
        torch.testing.assert_close(attn.sum(-1), torch.ones(64, 4))
        assert model.noise_scale == pytest.approx(model.dt ** (1.0 / alpha))


def test_drift_net_is_one_lipschitz():
    torch = pytest.importorskip("torch")
    from src.lde_net.model import DriftNet

    torch.manual_seed(0)
    net = DriftNet(32)
    for _ in range(30):  # power iterations converge with training-mode forward passes
        net(torch.randn(16, 32))
    net.eval()
    a, b = torch.randn(500, 32), torch.randn(500, 32)
    ratio = (net(a) - net(b)).norm(dim=1) / (a - b).norm(dim=1)
    assert float(ratio.max()) <= 1.05


def test_ldenet_training_reduces_loss_and_flags_ood():
    torch = pytest.importorskip("torch")
    from src.lde_net.model import LDENet, LDENetConfig, train_ldenet

    rng = np.random.default_rng(0)
    x = rng.standard_normal((512, 8)).astype(np.float32)
    y = (x[:, -1:] * 0.5 + 0.05 * rng.standard_normal((512, 2))).astype(np.float32)
    model = LDENet(LDENetConfig(input_dim=8, horizon=2, alpha=1.5, hidden=32))
    hist = train_ldenet(model, x, y, epochs=15, batch_size=64)
    assert hist["nll"][-1] < hist["nll"][0]
    g_in = model.uncertainty(torch.as_tensor(x)).mean()
    g_out = model.uncertainty(torch.as_tensor(x + 6.0 * rng.standard_normal(x.shape).astype(np.float32))).mean()
    assert float(g_out) > float(g_in)
