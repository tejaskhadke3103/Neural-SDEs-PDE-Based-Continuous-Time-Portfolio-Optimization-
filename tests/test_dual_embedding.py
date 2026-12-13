"""Phase 2 checks: dual-process ODEs, exact sigmoid derivatives and Taylor-matched networks."""
import numpy as np
import pytest

from src.dual_embedding.dual_odes import DualProcessODE, ShortRateDualModel, shifted_diffusion_coefficients
from src.dual_embedding.taylor_nn import (TaylorSigmoidNet, sigmoid, sigmoid_derivative_polynomials,
                                          sigmoid_derivatives_at_zero)
from src.sde_models.short_rates import (CIRParams, CKLSParams, VasicekParams, cir_mean, cir_variance,
                                        vasicek_mean, vasicek_variance)

VAS = VasicekParams(kappa=0.5, theta=0.04, sigma=0.012)
CIR = CIRParams(kappa=0.6, theta=0.035, sigma=0.06)


# ------------------------------------------------------- sigmoid algebra
def test_exact_sigmoid_derivatives_at_zero():
    d = sigmoid_derivatives_at_zero(7)
    assert d[0] == 0.5 and d[1] == 0.25 and d[2] == 0.0 and d[3] == -1.0 / 8.0
    # From sigma(x) = 1/2 + tanh(x/2)/2 = 1/2 + x/4 - x^3/48 + x^5/480 - 17 x^7/80640 + ...
    assert d[5] == pytest.approx(0.25, abs=1e-15)
    assert d[7] == pytest.approx(-17.0 / 16.0, abs=1e-15)
    assert np.all(d[2::2] == 0.0)  # sigma - 1/2 is odd


def test_sigmoid_derivative_recursion_matches_finite_differences_away_from_zero():
    polys = sigmoid_derivative_polynomials(3)
    z, h = 0.7, 1e-4
    u = sigmoid(z)
    second = sum(c * u ** i for i, c in enumerate(polys[2]))
    fd = (sigmoid(z + h) - 2 * sigmoid(z) + sigmoid(z - h)) / h ** 2
    assert second == pytest.approx(fd, rel=1e-6)


def test_network_taylor_coefficients_equal_true_taylor_series():
    """P_NN(l) truncated at N must agree with q r^l sigma^(l)(s) / l! when |s| is well inside the radius pi."""
    net = TaylorSigmoidNet(n_hidden=3, N=14)
    q, r, s = np.array([1.3, -0.7, 0.4]), np.array([0.5, -0.8, 0.9]), np.array([0.2, -0.4, 0.1])
    coeffs = net.taylor_coefficients(np.concatenate([q, r, s]))
    polys = sigmoid_derivative_polynomials(14)
    from math import factorial

    for l in range(6):
        exact = sum(qi * ri ** l * sum(c * sigmoid(si) ** i for i, c in enumerate(polys[l])) / factorial(l)
                    for qi, ri, si in zip(q, r, s))
        assert coeffs[l] == pytest.approx(exact, rel=1e-6, abs=1e-8)  # O((|s|/pi)^(N+1)) truncation


# ------------------------------------------------------------ dual ODEs
@pytest.mark.parametrize("params", [VAS, CIR], ids=["vasicek", "cir"])
@pytest.mark.parametrize("m", [1, 2, 3])
def test_shifted_dual_ode_has_exact_finite_closure(params, m):
    model = ShortRateDualModel(params, N=12, shifted=True)
    P = model.coefficients(m, 1.5)
    assert np.all(P[m + 1:] == 0.0)
    assert P[m] == pytest.approx(np.exp(-params.kappa * m * 1.5), rel=1e-9)
    if isinstance(params, VasicekParams):  # additive noise couples n to n+2 only, so parity is preserved
        odd_gap = (m - np.arange(m + 1)) % 2 == 1
        assert np.all(P[: m + 1][odd_gap] == 0.0)


def test_shifted_diffusion_coefficients_terminate():
    s = 0.01
    assert len(shifted_diffusion_coefficients(VAS, s, 12)) == 1
    assert len(shifted_diffusion_coefficients(CIR, s, 12)) == 2
    assert len(shifted_diffusion_coefficients(CKLSParams(0.02, -0.5, 0.3, 1.5), s, 12)) == 4
    assert len(shifted_diffusion_coefficients(CKLSParams(0.02, -0.5, 0.3, 0.8), s, 12)) == 13


@pytest.mark.parametrize("shifted", [True, False])
def test_dual_ode_moments_match_closed_form(shifted):
    r0 = np.linspace(0.0, 0.08, 17)
    for params, mean_fn, var_fn in ((VAS, lambda r: vasicek_mean(VAS, r, 1.0), lambda r: vasicek_variance(VAS, 1.0)),
                                    (CIR, lambda r: cir_mean(CIR, r, 1.0), lambda r: cir_variance(CIR, r, 1.0))):
        m1, m2 = ShortRateDualModel(params, N=12, shifted=shifted).raw_moments(r0, 1.0)
        np.testing.assert_allclose(m1, mean_fn(r0), atol=1e-12)
        np.testing.assert_allclose(m2 - m1 ** 2, var_fn(r0), atol=1e-12)


def test_rk45_matches_matrix_exponential():
    ode = ShortRateDualModel(CKLSParams(0.02, -0.5, 0.3, 1.5), N=12).ode
    np.testing.assert_allclose(ode.solve(2, 1.0), ode.solve_expm(2, 1.0), atol=1e-9)
    np.testing.assert_allclose(ode.solve(2, 1.0, method="Radau"), ode.solve_expm(2, 1.0), atol=1e-9)


def test_unshifted_fractional_gamma_is_rejected():
    with pytest.raises(ValueError):
        ShortRateDualModel(CKLSParams(0.02, -0.5, 0.3, 0.8), N=12, shifted=False)


# ------------------------------------------------- Taylor-matched networks
def test_reproduces_sugishita_ohkubo_ou_first_moment():
    """Paper set-up: dx = -x dt + dW, t = 1, n = 4 hidden nodes, N = 12."""
    ode = DualProcessODE([0.0, -1.0], [1.0], 12)
    net = TaylorSigmoidNet(n_hidden=4, N=12).fit(ode.solve(1, 1.0), n_starts=10)
    x = np.linspace(-2.0, 2.0, 41)
    assert np.max(np.abs(net(x) - x * np.exp(-1.0))) < 1e-3


@pytest.mark.parametrize("params", [VAS, CIR], ids=["vasicek", "cir"])
def test_dual_nn_moment_mse_near_equilibrium(params):
    model = ShortRateDualModel(params, N=12, shifted=True)
    y0 = np.linspace(-0.5, 0.5, 21)  # r_0 within half a stationary std of theta
    for m in (1, 2):
        net = TaylorSigmoidNet(n_hidden=6, N=12).fit(model.coefficients(m, 1.0), n_starts=10)
        mse = np.mean((net(y0) - model.state_moment(y0, m, 1.0)) ** 2)
        assert mse < 1e-5, (m, mse)


def test_shifting_the_origin_improves_accuracy_at_theta():
    t = 1.0
    errs = {}
    for shifted in (True, False):
        model = ShortRateDualModel(VAS, N=12, shifted=shifted)
        net = TaylorSigmoidNet(n_hidden=6, N=12).fit(model.coefficients(2, t), n_starts=10)
        x0 = model.to_state(np.array([VAS.theta]))
        errs[shifted] = abs(float(net(x0)[0] - model.state_moment(x0, 2, t)[0]))
    assert errs[True] < 1e-4 < errs[False]
