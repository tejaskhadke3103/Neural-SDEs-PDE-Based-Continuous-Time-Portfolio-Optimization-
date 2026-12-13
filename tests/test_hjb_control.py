"""Module 4: HJB solvers, policy decomposition, mean-variance stages and the backtest engine."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.sde_models.short_rates import CKLSParams, VasicekParams, vasicek_B
from src.portfolio_control import (
    HJBPINN, PINNConfig, PsiNet, ShortRateHJB, ThreeAssetMarket, ZhouLiLQ, build_asset_returns,
    certainty_equivalent, constrained_affine_vasicek, explicit_stability_limit, korn_kraft_g, korn_kraft_policy,
    korn_kraft_psi, markowitz_closed_form, markowitz_weights, performance_metrics, run_backtest, solve_box_qp,
    solve_hjb_fdm,
)
from src.portfolio_control.backtest import static_strategy
from src.portfolio_control.mean_variance import DualMomentForecaster

VAS = VasicekParams(kappa=0.15, theta=0.0124, sigma=0.0085)
MARKET = ThreeAssetMarket(VAS, lambda_r=-0.67, eta_s=0.06, sigma_s=0.197, rho=-0.05)
SD = VAS.sigma / np.sqrt(2 * VAS.kappa)
R_DOMAIN = (VAS.theta - 6 * SD, VAS.theta + 6 * SD)
T_EVAL = np.linspace(0.0, 0.95, 12)[:, None]
R_EVAL = np.linspace(VAS.theta - 3 * SD, VAS.theta + 3 * SD, 31)[None, :]


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def test_box_qp_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(50):
        A = rng.normal(size=(2, 2))
        Q = A @ A.T + 0.05 * np.eye(2)
        b = rng.normal(size=2)
        lo, hi = np.array([-0.5, 0.0]), np.array([1.0, 1.5])
        pi, val = solve_box_qp(b, Q, lo, hi)
        g1, g2 = np.meshgrid(np.linspace(lo[0], hi[0], 301), np.linspace(lo[1], hi[1], 301))
        grid = b[0] * g1 + b[1] * g2 - 0.5 * (Q[0, 0] * g1 ** 2 + 2 * Q[0, 1] * g1 * g2 + Q[1, 1] * g2 ** 2)
        assert val >= grid.max() - 1e-12
        assert np.all(pi >= lo - 1e-12) and np.all(pi <= hi + 1e-12)
    # unconstrained box -> Q^{-1} b; vectorised torch path agrees with numpy
    pi, _ = solve_box_qp(b, Q, -np.inf, np.inf)
    np.testing.assert_allclose(pi, np.linalg.solve(Q, b), rtol=1e-10)
    pt, _ = solve_box_qp(torch.tensor(b)[None], torch.tensor(Q)[None], 0.0, 1.0)
    np.testing.assert_allclose(pt.numpy()[0], solve_box_qp(b, Q, 0.0, 1.0)[0], atol=1e-14)


@pytest.mark.parametrize("gamma", [-2.0, -0.5, 0.0, 0.5, 0.75])
def test_crank_nicolson_matches_korn_kraft(gamma):
    res = solve_hjb_fdm(MARKET, gamma, 1.0, *R_DOMAIN, n_r=161, n_t=160)
    g_exact = korn_kraft_g(MARKET, gamma, T_EVAL, R_EVAL, 1.0)
    assert rel_l2(res.g_at(T_EVAL, R_EVAL), g_exact) < 0.015
    assert rel_l2(res.psi_at(T_EVAL, R_EVAL), korn_kraft_psi(MARKET, gamma, T_EVAL, R_EVAL, 1.0)) < 1e-4
    pol = res.policy(T_EVAL, R_EVAL)["total"]
    np.testing.assert_allclose(pol, korn_kraft_policy(MARKET, gamma, T_EVAL, 1.0, R_EVAL)["total"], atol=1e-4)


@pytest.mark.parametrize("gamma", [-2.0, 0.5])
def test_tanh_pinn_matches_korn_kraft(gamma):
    torch.set_num_threads(4)
    pinn = HJBPINN(ShortRateHJB(MARKET, gamma, 1.0, (VAS.theta - 4 * SD, VAS.theta + 4 * SD)),
                   PINNConfig(adam_steps=1200, lbfgs_iters=250, batch=768, lbfgs_points=2048))
    pinn.train()
    assert rel_l2(pinn.g(T_EVAL, R_EVAL), korn_kraft_g(MARKET, gamma, T_EVAL, R_EVAL, 1.0)) < 0.015
    psi_r = pinn.grad(T_EVAL, R_EVAL)[..., 0]
    assert rel_l2(psi_r, vasicek_B(VAS.kappa, 1.0 - T_EVAL) + 0 * R_EVAL) < 0.05


def test_kelly_has_zero_hedging_demand():
    t = np.linspace(0, 1, 11)
    kk = korn_kraft_policy(MARKET, 0.0, t, 1.0)
    assert np.all(kk["hedge"] == 0.0)
    assert np.allclose(korn_kraft_g(MARKET, 0.0, t, VAS.theta, 1.0), 1.0)
    res = solve_hjb_fdm(MARKET, 0.0, 1.0, *R_DOMAIN, n_r=101, n_t=50)
    assert np.abs(res.policy(T_EVAL, R_EVAL)["hedge"]).max() < 1e-12
    # risk-averse investors (gamma < 0) over-weight the bond to hedge falling rates, gamma > 0 under-weight it
    assert korn_kraft_policy(MARKET, -2.0, 0.0, 1.0)["hedge"][0] > 0 > korn_kraft_policy(MARKET, 0.5, 0.0, 1.0)["hedge"][0]


def test_effective_duration_override_keeps_closed_form_consistent():
    """A realised-vol bond loading B_eff changes the hedge to -(gamma/(1-gamma)) B(T-t)/B_eff; FDM must agree."""
    m = ThreeAssetMarket(VAS, -0.4, 0.06, 0.197, -0.05, duration=5.6)
    assert m.B_bond == 5.6 and np.isclose(m.Sigma(np.array(0.0))[0, 0], -5.6 * VAS.sigma)
    res = solve_hjb_fdm(m, -2.0, 1.0, *R_DOMAIN, n_r=161, n_t=160)
    kk = korn_kraft_policy(m, -2.0, T_EVAL, 1.0, R_EVAL)
    np.testing.assert_allclose(kk["hedge"][..., 0], (2.0 / 3.0) * vasicek_B(VAS.kappa, 1.0 - T_EVAL) / 5.6 + 0 * R_EVAL)
    np.testing.assert_allclose(res.policy(T_EVAL, R_EVAL)["total"], kk["total"], atol=1e-4)


def test_relu_has_zero_second_derivative_tanh_does_not():
    torch.manual_seed(0)
    x = torch.linspace(-1, 1, 101, dtype=torch.float64)
    inputs = torch.stack([torch.zeros_like(x), x], -1).requires_grad_(True)
    for act, expect_zero in (("relu", True), ("tanh", False)):
        net = PsiNet(2, 32, 3, act)
        out = net(inputs)
        d1 = torch.autograd.grad(out.sum(), inputs, create_graph=True)[0][:, 1]
        d2 = torch.autograd.grad(d1.sum(), inputs, allow_unused=True)[0]
        d2 = torch.zeros_like(x) if d2 is None else d2[:, 1]
        if expect_zero:
            assert torch.all(d2 == 0)          # d^2 log g / dr^2 = gamma (T - t) N_rr = 0: no curvature possible
        else:
            assert d2.abs().max() > 1e-3


def test_constrained_vasicek_affine_matches_fdm():
    psi_K, policy_K = constrained_affine_vasicek(MARKET, -2.0, 1.0, 0.0, 1.5)
    res = solve_hjb_fdm(MARKET, -2.0, 1.0, *R_DOMAIN, n_r=161, n_t=160, lo=0.0, hi=1.5)
    assert rel_l2(res.psi_at(T_EVAL, R_EVAL), psi_K(T_EVAL, R_EVAL)) < 1e-4
    np.testing.assert_allclose(res.policy(T_EVAL, R_EVAL)["total"], policy_K(T_EVAL + 0 * R_EVAL), atol=1e-4)
    assert np.all(policy_K(T_EVAL) <= 1.5 + 1e-12)


def test_explicit_euler_cfl():
    dt_star = explicit_stability_limit(MARKET, *R_DOMAIN, 241)
    stable = solve_hjb_fdm(MARKET, -2.0, 1.0, *R_DOMAIN, n_r=241, n_t=int(np.ceil(2.0 / dt_star)), scheme="explicit")
    unstable = solve_hjb_fdm(MARKET, -2.0, 1.0, *R_DOMAIN, n_r=241, n_t=int(np.ceil(0.4 / dt_star)),
                             scheme="explicit", record_sup=True)
    assert rel_l2(stable.g_at(T_EVAL, R_EVAL), korn_kraft_g(MARKET, -2.0, T_EVAL, R_EVAL, 1.0)) < 1e-3
    assert not np.isfinite(unstable.sup_norm[-1]) or unstable.sup_norm[-1] > 1e10


def test_ckls_fdm_converges_and_respects_box():
    ckls = CKLSParams(alpha=0.15 * 0.0124, beta=-0.15, sigma=0.018, gamma=0.14)
    m = ThreeAssetMarket(ckls, -0.67, 0.06, 0.197, -0.05)
    coarse = solve_hjb_fdm(m, -2.0, 1.0, 0.0, 0.10, n_r=201, n_t=200, lo=0.0, hi=1.5)
    fine = solve_hjb_fdm(m, -2.0, 1.0, 0.0, 0.10, n_r=401, n_t=400, lo=0.0, hi=1.5)
    r = np.linspace(0.005, 0.06, 12)
    assert np.abs(coarse.psi_at(0.0, r) - fine.psi_at(0.0, r)).max() < 5e-4
    pol = fine.policy(0.0, r)["total"]
    assert np.all((pol >= -1e-12) & (pol <= 1.5 + 1e-12))


def test_markowitz_slsqp():
    eta = np.array([0.02, 0.06])
    C = np.array([[0.03 ** 2, -0.3 * 0.03 * 0.2], [-0.3 * 0.03 * 0.2, 0.2 ** 2]])
    np.testing.assert_allclose(markowitz_weights(eta, C, 3.0, -50, 50), markowitz_closed_form(eta, C, 3.0), atol=1e-6)
    boxed = markowitz_weights(eta, C, 3.0, 0.0, 1.5)
    np.testing.assert_allclose(boxed, solve_box_qp(eta, 3.0 * C, 0.0, 1.5)[0], atol=1e-6)


def test_zhou_li_mean_and_variance_by_monte_carlo():
    eta, S = np.array([0.02, 0.05]), np.array([[-0.03, 0.0], [0.04, 0.18]])
    t = np.linspace(0.0, 1.0, 253)
    lq = ZhouLiLQ(eta, S, t, np.full_like(t, 0.02), target_excess=0.04)
    assert np.isclose(lq.expected_terminal(), lq.mu_target)
    rng = np.random.default_rng(1)
    X = np.ones(40_000)
    dt = t[1] - t[0]
    for k in range(len(t) - 1):
        u = lq.dollar_control(t[k], X[:, None])
        dW = rng.standard_normal((len(X), 2)) * np.sqrt(dt)
        X = X + (0.02 * X + u @ eta) * dt + np.einsum("ni,ij,nj->n", u, S, dW)
    assert abs(X.mean() - lq.mu_target) < 4e-3
    assert abs(X.var() / lq.terminal_variance() - 1.0) < 0.05


def test_dual_moment_forecaster():
    ckls = CKLSParams(alpha=0.15 * 0.0124, beta=-0.15, sigma=0.018, gamma=0.14)
    h = 5 / 252
    fc = DualMomentForecaster(ckls, h).fit()
    r = np.array([0.003, 0.0124, 0.025, 0.05])
    mean, var = fc.moments(r)
    np.testing.assert_allclose(mean, r + 0.15 * (0.0124 - r) * h, atol=2e-5)
    np.testing.assert_allclose(var, ckls.diffusion(r) ** 2 * h, rtol=0.1)


def _toy_returns(n=300):
    idx = pd.bdate_range("2020-01-01", periods=n)
    rng = np.random.default_rng(3)
    y = pd.DataFrame({"3M": 0.01 + 0.0 * np.arange(n), "5Y": 0.02 + np.cumsum(rng.normal(0, 3e-4, n))}, idx)
    px = pd.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(2e-4, 0.01, n)))}, idx)
    return build_asset_returns(y, px)


def test_backtest_engine_static_portfolios():
    R = _toy_returns()
    cash = run_backtest("cash", R, static_strategy([0.0, 0.0]), R.index[0], R.index[-1], cost_bp=5.0)
    np.testing.assert_allclose(cash.wealth.iloc[-1], np.prod(1 + R["cash"]), rtol=1e-12)
    eq = run_backtest("eq", R, static_strategy([0.0, 1.0]), R.index[0], R.index[-1], cost_bp=0.0)
    np.testing.assert_allclose(eq.wealth.iloc[-1], np.prod(1 + R["equity"]), rtol=1e-12)
    m = performance_metrics(eq, R["cash"])
    assert m["MaxDrawdown"] <= 0 and m["AvgGrossLeverage"] == pytest.approx(1.0)
    # costs only reduce wealth; certainty equivalent is below the mean for risk-averse gamma
    mix = run_backtest("mix", R, static_strategy([0.4, 0.6]), R.index[0], R.index[-1], cost_bp=10.0)
    mix0 = run_backtest("mix0", R, static_strategy([0.4, 0.6]), R.index[0], R.index[-1], cost_bp=0.0)
    assert mix.wealth.iloc[-1] < mix0.wealth.iloc[-1]
    assert certainty_equivalent(mix0.returns, -2.0) < certainty_equivalent(mix0.returns, 0.0)
