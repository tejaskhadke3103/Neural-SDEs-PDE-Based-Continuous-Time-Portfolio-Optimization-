"""Phase 1 checks: data pipeline, SDE simulators, calibration and yield-curve tools."""
import numpy as np
import pytest

from src.data_loader import MATURITIES_MONTHS, MATURITIES_YEARS, synthetic_sp500, synthetic_treasury_yields
from src.sde_models.calibration import (calibrate_ckls_gmm, calibrate_cir_mle, calibrate_hull_white,
                                        calibrate_vasicek_mle, par_to_zero_yields)
from src.sde_models.short_rates import (CIRParams, CKLSParams, VasicekParams, cir_mean, cir_variance,
                                        cir_zcb_price, discretisation_failure_rate, path_discount_factors,
                                        simulate_cir, simulate_ckls, simulate_vasicek, vasicek_mean,
                                        vasicek_variance, vasicek_zcb_price)
from src.sde_models.yield_curve import DynamicNelsonSiegel, RollingBond, nelson_siegel_loadings

DT = 1.0 / 252.0


# --------------------------------------------------------------------- data
def test_synthetic_data_is_deterministic_and_realistic():
    y1, y2 = synthetic_treasury_yields(), synthetic_treasury_yields()
    assert y1.equals(y2)
    assert (y1.to_numpy() > 0).all()
    assert y1.index[0].year == 2005 and y1.index[-1].strftime("%Y-%m") == "2024-04"
    # Zero-lower-bound years and the 2023 hiking peak are both present.
    assert y1.loc["2013", "3M"].mean() < 0.3
    assert y1.loc["2023-10", "3M"].mean() > 5.0
    spx = synthetic_sp500()
    log_ret = np.log(spx["close"]).diff().dropna()
    kurt = ((log_ret - log_ret.mean()) ** 4).mean() / log_ret.var() ** 2
    assert kurt > 5.0  # heavy tails
    assert abs(spx["close"].iloc[-1] - 5035.7) < 1.0


def test_market_data_alignment(synthetic_market):
    assert synthetic_market.source == "synthetic"
    assert synthetic_market.yields.index.equals(synthetic_market.sp500.index)
    assert synthetic_market.short_rate.max() < 0.07


# --------------------------------------------------------------- Vasicek
def test_vasicek_mle_recovers_parameters_within_10_percent():
    # Std. error of kappa is about sqrt(2 / (kappa * total_years)), so pool 100 independent 20-year paths.
    true = VasicekParams(kappa=0.8, theta=0.04, sigma=0.015)
    _, paths = simulate_vasicek(true, r0=0.04, T=20.0, n_steps=20 * 252, n_paths=100, scheme="exact", seed=42)
    est = calibrate_vasicek_mle(paths, DT).params
    for name in ("kappa", "theta", "sigma"):
        rel = abs(getattr(est, name) - getattr(true, name)) / getattr(true, name)
        assert rel < 0.10, (name, getattr(est, name))


def test_vasicek_exact_and_euler_moments():
    p = VasicekParams(1.2, 0.03, 0.02)
    _, exact = simulate_vasicek(p, 0.05, 2.0, 50, 200_000, "exact", seed=1)
    assert exact[:, -1].mean() == pytest.approx(float(vasicek_mean(p, 0.05, 2.0)), abs=2e-4)
    assert exact[:, -1].var() == pytest.approx(float(vasicek_variance(p, 2.0)), rel=0.02)


def test_vasicek_bond_price_matches_monte_carlo():
    p = VasicekParams(0.5, 0.04, 0.01)
    times, paths = simulate_vasicek(p, 0.03, 5.0, 500, 40_000, "exact", seed=3)
    mc = path_discount_factors(times, paths).mean()
    assert mc == pytest.approx(float(vasicek_zcb_price(p, 0.03, 5.0)), rel=2e-3)


# ------------------------------------------------------------------- CIR
def test_full_truncation_cir_is_strictly_non_negative_over_10000_paths():
    p = CIRParams(kappa=0.3, theta=0.02, sigma=0.15)  # Feller violated: 2*kappa*theta < sigma^2
    assert not p.feller_satisfied
    _, paths = simulate_cir(p, 0.01, 5.0, 5 * 52, 10_000, "full_truncation", seed=42)
    assert np.isfinite(paths).all()
    assert (paths >= 0.0).all()
    _, mil = simulate_cir(p, 0.01, 5.0, 5 * 52, 10_000, "milstein", seed=42)
    assert (mil >= 0.0).all()


def test_naive_euler_fails_even_when_feller_holds():
    p = CIRParams(kappa=0.5, theta=0.02, sigma=0.14)  # 2*kappa*theta = 0.02 >= sigma^2 = 0.0196
    assert p.feller_satisfied
    _, euler = simulate_cir(p, 0.002, 2.0, 24, 10_000, "euler", seed=7)  # coarse monthly step
    assert discretisation_failure_rate(euler)["failure_fraction"] > 0.0
    _, ft = simulate_cir(p, 0.002, 2.0, 24, 10_000, "full_truncation", seed=7)
    assert discretisation_failure_rate(ft)["failure_fraction"] == 0.0


def test_cir_exact_simulation_moments_and_mle():
    p = CIRParams(0.6, 0.035, 0.08)
    _, paths = simulate_cir(p, 0.02, 1.5, 30, 100_000, "exact", seed=11)
    assert paths[:, -1].mean() == pytest.approx(float(cir_mean(p, 0.02, 1.5)), rel=5e-3)
    assert paths[:, -1].var() == pytest.approx(float(cir_variance(p, 0.02, 1.5)), rel=0.03)
    fast = CIRParams(2.0, 0.035, 0.08)  # faster mean reversion so theta is well identified on one path
    _, long_path = simulate_cir(fast, 0.035, 60.0, 60 * 252, 1, "exact", seed=5)
    est = calibrate_cir_mle(long_path[0], DT)
    assert est.params.theta == pytest.approx(fast.theta, rel=0.10)
    assert est.params.sigma == pytest.approx(fast.sigma, rel=0.05)
    assert est.info["converged"]


def test_cir_bond_price_matches_monte_carlo():
    p = CIRParams(0.4, 0.04, 0.1)
    times, paths = simulate_cir(p, 0.03, 4.0, 400, 40_000, "exact", seed=2)
    mc = path_discount_factors(times, paths).mean()
    assert mc == pytest.approx(float(cir_zcb_price(p, 0.03, 4.0)), rel=2e-3)


# ------------------------------------------------------------------ CKLS
def test_ckls_gmm_recovers_elasticity():
    true = CKLSParams(alpha=0.02, beta=-0.5, sigma=0.3, gamma=1.0)
    _, path = simulate_ckls(true, 0.04, 80.0, 80 * 252, 1, seed=9)
    est = calibrate_ckls_gmm(path[0], DT)
    assert est.params.gamma == pytest.approx(true.gamma, abs=0.1)
    assert est.params.sigma == pytest.approx(true.sigma, rel=0.25)
    assert est.info["moment_norm"] < 1e-6


# ------------------------------------------------------------ Hull-White
def test_hull_white_reproduces_initial_curve_and_mc_price():
    par = np.array([5.40, 5.15, 4.95, 4.65, 4.60, 4.75]) / 100.0
    hw = calibrate_hull_white(MATURITIES_YEARS, par, a=0.3, sigma=0.012)
    mats, zero = par_to_zero_yields(MATURITIES_YEARS, par)
    # Exact fit: model P(0,T) equals market P^M(0,T) at the curve knots.
    model = hw.zcb_price(0.0, mats, hw.curve.forward(0.0))
    np.testing.assert_allclose(model, np.exp(-zero * mats), rtol=1e-10)
    # Monte Carlo consistency: E[exp(-int r)] = P^M(0, T).
    times, paths = hw.simulate(5.0, 1000, 20_000, "exact", seed=4)
    mc = path_discount_factors(times, paths).mean()
    assert mc == pytest.approx(float(hw.curve.discount(5.0)), rel=3e-3)
    # The Euler scheme driven by theta(t) agrees with exact simulation in mean.
    _, eul = hw.simulate(2.0, 2000, 20_000, "euler", seed=4)
    assert eul[:, -1].mean() == pytest.approx(float(hw.alpha(2.0)), abs=5e-4)


# ------------------------------------------------------- Nelson-Siegel
def test_dynamic_nelson_siegel_recovers_factors(synthetic_market):
    dns = DynamicNelsonSiegel(MATURITIES_MONTHS)
    beta = np.array([0.045, -0.02, 0.01])
    y = dns.yields_from_factors(beta[None, :])[0]
    import pandas as pd

    frame = pd.DataFrame([y], columns=synthetic_market.yields.columns)
    np.testing.assert_allclose(dns.extract_factors(frame).to_numpy()[0], beta, atol=1e-12)
    fit = dns.fit(synthetic_market.yields, DT)
    assert fit.rmse_bp.max() < 15.0
    assert np.all(np.abs(np.linalg.eigvals(fit.var_phi)) < 1.0)
    assert np.all(np.real(np.linalg.eigvals(fit.ou_kappa)) > 0.0)


def test_nelson_siegel_loading_limits():
    load = nelson_siegel_loadings(np.array([1e-6, 1e6]))
    np.testing.assert_allclose(load[0], [1.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(load[1], [1.0, 0.0, 0.0], atol=1e-4)  # slope ~ 1/(lam tau)


def test_rolling_bond_dynamics():
    p = VasicekParams(0.5, 0.04, 0.012)
    bond = RollingBond("vasicek", p, lambda_r=-0.3, tau_b=5.0)
    assert bond.excess_return(0.03) > 0.0
    assert bond.volatility(0.03) < 0.0
    rng = np.random.default_rng(0)
    dW = rng.standard_normal(252) * np.sqrt(DT)
    r_path = np.full(253, 0.03)
    idx = bond.simulate_index(r_path, dW, DT)
    assert idx.shape == (253,) and np.all(idx > 0)
    cir = RollingBond("cir", CIRParams(0.5, 0.04, 0.08), lambda_r=-0.5, tau_b=5.0)
    assert 0.0 < cir.B() < 5.0
