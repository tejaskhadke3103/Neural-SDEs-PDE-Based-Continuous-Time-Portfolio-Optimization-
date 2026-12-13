r"""Calibration of short-rate models to a discretely observed rate series.

* Vasicek: exact conditional Gaussian AR(1) maximum likelihood.
* CIR: weighted OLS start value, refined by the exact non-central chi-square likelihood.
* Hull-White: cubic-spline zero curve -> instantaneous forwards -> exact theta(t).
* CKLS: Generalised Method of Moments with the four Chan et al. (1992) moment conditions.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, stats
from scipy.interpolate import CubicSpline

from .short_rates import CIRParams, CKLSParams, HullWhiteModel, VasicekParams


@dataclass
class CalibrationResult:
    params: object
    log_likelihood: float = float("nan")
    std_errors: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Vasicek: exact AR(1) MLE
# ---------------------------------------------------------------------------
def calibrate_vasicek_mle(r: np.ndarray, dt: float, theta: float | None = None,
                          kappa_min: float | None = None) -> CalibrationResult:
    r"""Exact MLE. With b = e^{-kappa dt}, r_{k+1} = theta (1-b) + b r_k + eps and Var(eps) = sigma^2 (1-b^2) / (2 kappa).

    The conditional Gaussian MLE of (a, b, s^2) is OLS, which maps one-to-one onto (kappa, theta, sigma).
    A 2-D input of shape (n_paths, n_obs) pools the transitions of independent paths.

    Restricted variants for near-unit-root samples (e.g. U.S. T-bills 2005-2024, where the
    unrestricted b is about 1 and theta is not identified):
      * ``theta`` fixes the long-run mean ("mean targeting"), so kappa comes from a no-intercept
        regression of (r_{k+1} - theta) on (r_k - theta);
      * ``kappa_min`` imposes b <= exp(-kappa_min dt) and re-optimises the intercept.
    """
    r = np.asarray(r, dtype=float)
    r2 = np.atleast_2d(r)
    x, y = r2[:, :-1].ravel(), r2[:, 1:].ravel()
    n = len(x)
    X = np.column_stack([np.ones(n), x])
    if theta is None:
        (a, b), *_ = np.linalg.lstsq(X, y, rcond=None)
    else:
        b = float(np.dot(x - theta, y - theta) / np.dot(x - theta, x - theta))
    b_max = 1.0 - 1e-10 if kappa_min is None else float(np.exp(-kappa_min * dt))
    b_clipped = float(np.clip(b, 1e-8, b_max))  # stationarity guard / kappa floor
    restricted = (b_clipped != b) or theta is not None
    b = b_clipped
    a = float(np.mean(y - b * x)) if theta is None else theta * (1.0 - b)
    resid = y - a - b * x
    s2 = float(resid @ resid / n)
    kappa = -np.log(b) / dt
    theta = a / (1.0 - b)
    sigma = np.sqrt(s2 * 2.0 * kappa / (1.0 - b ** 2))
    loglik = -0.5 * n * (np.log(2.0 * np.pi * s2) + 1.0)

    # Delta-method standard errors from the OLS covariance of (a, b).
    cov_ab = s2 * np.linalg.inv(X.T @ X)
    grad_kappa = np.array([0.0, -1.0 / (b * dt)])
    grad_theta = np.array([1.0 / (1.0 - b), a / (1.0 - b) ** 2])
    se = {"kappa": float(np.sqrt(grad_kappa @ cov_ab @ grad_kappa)),
          "theta": float(np.sqrt(grad_theta @ cov_ab @ grad_theta)),
          "sigma": float(sigma / np.sqrt(2.0 * n))}
    return CalibrationResult(VasicekParams(float(kappa), float(theta), float(sigma)), loglik, se,
                             {"n_obs": n, "restricted": restricted, "ar_coefficient": b})


# ---------------------------------------------------------------------------
# CIR: weighted OLS + exact non-central chi-square MLE
# ---------------------------------------------------------------------------
def cir_ols_estimate(r: np.ndarray, dt: float, floor: float = 1e-4) -> CIRParams:
    r"""(r_{k+1} - r_k)/sqrt(r_k) = kappa theta dt / sqrt(r_k) - kappa sqrt(r_k) dt + sigma sqrt(dt) eps."""
    r = np.maximum(np.asarray(r, dtype=float), floor)
    x, y = r[:-1], r[1:]
    sx = np.sqrt(x)
    lhs = (y - x) / sx
    design = np.column_stack([dt / sx, -sx * dt])
    (kt, kappa), *_ = np.linalg.lstsq(design, lhs, rcond=None)
    kappa = max(float(kappa), 1e-3)
    theta = max(float(kt) / kappa, floor)
    sigma = float(np.std(lhs - design @ np.array([kt, kappa]), ddof=2) / np.sqrt(dt))
    return CIRParams(kappa, theta, sigma)


def cir_log_likelihood(params: CIRParams, r: np.ndarray, dt: float) -> float:
    r"""Exact transition density: 2 c r_{k+1} | r_k ~ chi'^2(df = 4 kappa theta / sigma^2, nc = 2 c r_k e^{-kappa dt}).

    Here c = 2 kappa / (sigma^2 (1 - e^{-kappa dt})).
    """
    k, th, s = params.kappa, params.theta, params.sigma
    c = 2.0 * k / (s ** 2 * (1.0 - np.exp(-k * dt)))
    x, y = r[:-1], r[1:]
    df = 4.0 * k * th / s ** 2
    nc = 2.0 * c * x * np.exp(-k * dt)
    logpdf = stats.ncx2.logpdf(2.0 * c * y, df, nc) + np.log(2.0 * c)
    return float(np.sum(logpdf))


def calibrate_cir_mle(r: np.ndarray, dt: float, floor: float = 1e-4, theta: float | None = None,
                      kappa_min: float = 1e-3) -> CalibrationResult:
    """CIR calibration: weighted OLS start, then exact ncx2 MLE over log-parameters (L-BFGS-B).

    ``theta`` (mean targeting) and ``kappa_min`` restrict the MLE in the same way as the Vasicek routine.
    """
    r = np.maximum(np.asarray(r, dtype=float), floor)
    start = cir_ols_estimate(r, dt, floor)
    k0 = max(start.kappa, kappa_min * 1.01)
    log_theta_fixed = None if theta is None else np.log(max(theta, floor))

    def unpack(z):
        if log_theta_fixed is None:
            return CIRParams(*np.exp(z))
        return CIRParams(np.exp(z[0]), np.exp(log_theta_fixed), np.exp(z[1]))

    def nll(z):
        value = -cir_log_likelihood(unpack(z), r, dt)
        return value if np.isfinite(value) else 1e12

    kb, tb, sb = (np.log(kappa_min), np.log(50.0)), (np.log(1e-4), np.log(0.5)), (np.log(1e-4), np.log(2.0))
    if log_theta_fixed is None:
        z0, bounds = np.log([k0, start.theta, start.sigma]), [kb, tb, sb]
    else:
        z0, bounds = np.log([k0, start.sigma]), [kb, sb]
    res = optimize.minimize(nll, z0, method="L-BFGS-B", bounds=bounds)
    params = unpack(res.x)
    params = CIRParams(float(params.kappa), float(params.theta), float(params.sigma))
    if log_theta_fixed is not None:  # report standard errors in the (kappa, theta, sigma) layout
        res.x = np.array([res.x[0], log_theta_fixed, res.x[1]])
        hi = res.hess_inv.todense() if hasattr(res.hess_inv, "todense") else np.asarray(res.hess_inv)
        full = np.zeros((3, 3))
        full[np.ix_([0, 2], [0, 2])] = hi
        res.hess_inv = full
    hess_inv = res.hess_inv.todense() if hasattr(res.hess_inv, "todense") else np.asarray(res.hess_inv)
    se_log = np.sqrt(np.clip(np.diag(hess_inv), 0.0, None))
    se = {name: float(val * s) for name, val, s in zip(("kappa", "theta", "sigma"), np.exp(res.x), se_log)}
    return CalibrationResult(params, -float(res.fun), se,
                             {"ols_start": start, "converged": bool(res.success), "n_obs": len(r) - 1,
                              "feller_ratio": params.feller_ratio})


# ---------------------------------------------------------------------------
# Hull-White: zero curve, forward curve and theta(t)
# ---------------------------------------------------------------------------
def par_to_zero_yields(maturities: np.ndarray, par_yields: np.ndarray, freq: int = 2) -> tuple[np.ndarray, np.ndarray]:
    r"""Bootstrap continuously compounded zero yields from CMT par yields.

    Maturities of one year or less are treated as zero-coupon bills (bond-equivalent yield). Longer
    maturities are par bonds with ``freq`` coupons a year. A cubic spline of par yields on the coupon
    grid feeds a standard bootstrap of discount factors.
    """
    mats = np.asarray(maturities, dtype=float)
    par = np.asarray(par_yields, dtype=float)
    grid = np.arange(1.0 / freq, mats.max() + 1e-9, 1.0 / freq)
    par_spline = CubicSpline(mats, par, bc_type="natural")
    par_grid = np.where(grid <= mats.min(), par[0], par_spline(np.clip(grid, mats.min(), mats.max())))
    disc = np.empty_like(grid)
    for i, (t, c) in enumerate(zip(grid, par_grid)):
        if t <= 1.0 + 1e-9:
            disc[i] = (1.0 + c / freq) ** (-freq * t)
        else:
            coupon = c / freq
            disc[i] = (1.0 - coupon * disc[:i].sum()) / (1.0 + coupon)
    zero_grid = -np.log(disc) / grid
    bills = mats <= 1.0 + 1e-9
    zero = np.interp(mats, grid, zero_grid)
    zero[bills] = freq * np.log1p(par[bills] / freq)
    return mats, zero


class ForwardCurve:
    r"""Smooth discount curve from a natural cubic spline of G(t) = t y(t) = -ln P(0,t).

    f(0,t) = G'(t) and df/dt = G''(t), both analytic from the spline.
    """

    def __init__(self, maturities: np.ndarray, zero_yields: np.ndarray):
        mats = np.concatenate([[0.0], np.asarray(maturities, dtype=float)])
        G = np.concatenate([[0.0], np.asarray(maturities, dtype=float) * np.asarray(zero_yields, dtype=float)])
        self.maturities = mats[1:]
        self.zero_yields = np.asarray(zero_yields, dtype=float)
        self._spline = CubicSpline(mats, G, bc_type="natural")
        self._max = mats.max()

    def log_discount(self, t):
        t = np.clip(np.asarray(t, dtype=float), 0.0, self._max)
        return -self._spline(t)

    def discount(self, t):
        return np.exp(self.log_discount(t))

    def zero_yield(self, t):
        t = np.asarray(t, dtype=float)
        safe = np.where(t > 1e-8, t, 1e-8)
        return self._spline(np.clip(safe, 0.0, self._max)) / safe

    def forward(self, t):
        return self._spline(np.clip(np.asarray(t, dtype=float), 0.0, self._max), 1)

    def forward_slope(self, t):
        return self._spline(np.clip(np.asarray(t, dtype=float), 0.0, self._max), 2)


def calibrate_hull_white(maturities: np.ndarray, par_yields: np.ndarray, a: float, sigma: float,
                         par_input: bool = True) -> HullWhiteModel:
    """Fit the initial curve exactly; (a, sigma) usually come from the Vasicek MLE on the short rate."""
    mats, zero = par_to_zero_yields(maturities, par_yields) if par_input else (np.asarray(maturities), np.asarray(par_yields))
    return HullWhiteModel(a, sigma, ForwardCurve(mats, zero))


# ---------------------------------------------------------------------------
# CKLS: GMM (Chan, Karolyi, Longstaff & Sanders 1992)
# ---------------------------------------------------------------------------
def ckls_moments(theta: np.ndarray, r: np.ndarray, dt: float) -> np.ndarray:
    """(n_obs, 4) matrix of moment contributions."""
    alpha, beta, sigma, gamma = theta
    x, y = r[:-1], r[1:]
    e = y - x - (alpha + beta * x) * dt
    v = e ** 2 - sigma ** 2 * np.maximum(x, 0.0) ** (2.0 * gamma) * dt
    return np.column_stack([e, e * x, v, v * x])


def _newey_west(g: np.ndarray, lags: int) -> np.ndarray:
    g = g - g.mean(axis=0)
    n = len(g)
    S = g.T @ g / n
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        gamma = g[lag:].T @ g[:-lag] / n
        S += w * (gamma + gamma.T)
    return S


def calibrate_ckls_gmm(r: np.ndarray, dt: float, floor: float = 1e-4, nw_lags: int = 5,
                       drift: tuple[float, float] | None = None) -> CalibrationResult:
    r"""Exactly identified GMM: 4 moment conditions for (alpha, beta, sigma, gamma).

    The first two conditions are the OLS normal equations of the drift regression, so (alpha, beta)
    come from OLS. (sigma, gamma) then solve the two variance conditions. A final joint solve on
    scale-normalised moments gives the GMM estimate, and Newey-West HAC gives standard errors.

    ``drift = (kappa, theta)`` fixes alpha = kappa theta and beta = -kappa (e.g. from the restricted
    Vasicek fit) and estimates (sigma, gamma) from the two variance conditions only (two-step GMM).
    """
    r = np.maximum(np.asarray(r, dtype=float), floor)
    x, y = r[:-1], r[1:]
    X = np.column_stack([np.ones_like(x), x]) * dt
    if drift is None:
        (alpha0, beta0), *_ = np.linalg.lstsq(X, y - x, rcond=None)
    else:
        alpha0, beta0 = drift[0] * drift[1], -drift[0]
    e = y - x - X @ np.array([alpha0, beta0])
    # Variance start value: log(e^2 / dt) ~ 2 log sigma + 2 gamma log r.
    A = np.column_stack([np.ones_like(x), 2.0 * np.log(x)])
    (c0, g0), *_ = np.linalg.lstsq(A, np.log(e ** 2 / dt + 1e-300), rcond=None)
    g0 = float(np.clip(g0, 0.05, 1.95))
    s0 = float(np.sqrt(np.mean(e ** 2 / dt) / np.mean(x ** (2 * g0))))

    scale = np.std(ckls_moments(np.array([alpha0, beta0, s0, g0]), r, dt), axis=0) + 1e-300

    if drift is None:
        def resid(z):
            th = np.array([z[0], z[1], np.exp(z[2]), z[3]])
            return ckls_moments(th, r, dt).mean(axis=0) / scale * np.sqrt(len(x))

        z0 = np.array([alpha0, beta0, np.log(s0), g0])
        bounds = ([-np.inf, -np.inf, np.log(1e-5), 0.0], [np.inf, np.inf, np.log(20.0), 2.5])
    else:
        def resid(z):
            th = np.array([alpha0, beta0, np.exp(z[0]), z[1]])
            return (ckls_moments(th, r, dt).mean(axis=0) / scale)[2:] * np.sqrt(len(x))

        z0 = np.array([np.log(s0), g0])
        bounds = ([np.log(1e-5), 0.0], [np.log(20.0), 2.5])
    sol = optimize.least_squares(resid, z0, bounds=bounds, method="trf", xtol=1e-14, ftol=1e-14,
                                 gtol=1e-14, max_nfev=5000)
    if drift is None:
        theta_hat = np.array([sol.x[0], sol.x[1], np.exp(sol.x[2]), sol.x[3]])
    else:
        theta_hat = np.array([alpha0, beta0, np.exp(sol.x[0]), sol.x[1]])

    # GMM sandwich covariance for an exactly identified system: (D' S^-1 D)^-1 / n.
    g = ckls_moments(theta_hat, r, dt)
    S = _newey_west(g, nw_lags)
    eps = 1e-6 * np.maximum(np.abs(theta_hat), 1e-4)
    D = np.empty((4, 4))
    for j in range(4):
        tp, tm = theta_hat.copy(), theta_hat.copy()
        tp[j] += eps[j]
        tm[j] -= eps[j]
        D[:, j] = (ckls_moments(tp, r, dt).mean(axis=0) - ckls_moments(tm, r, dt).mean(axis=0)) / (2 * eps[j])
    # With a fixed drift only (sigma, gamma) are estimated, from the two variance moments.
    idx = np.arange(4) if drift is None else np.array([2, 3])
    se_vals = np.full(4, np.nan)
    try:
        D_sub, S_sub = D[np.ix_(idx, idx)], S[np.ix_(idx, idx)]
        cov = np.linalg.inv(D_sub.T @ np.linalg.solve(S_sub, D_sub)) / len(x)
        se_vals[idx] = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except np.linalg.LinAlgError:
        pass
    names = ("alpha", "beta", "sigma", "gamma")
    params = CKLSParams(*map(float, theta_hat))
    used = g.mean(axis=0)[idx] / scale[idx]
    return CalibrationResult(params, float("nan"), dict(zip(names, map(float, se_vals))),
                             {"moment_norm": float(np.linalg.norm(used)), "n_obs": len(x),
                              "converged": bool(sol.success), "restricted_drift": drift is not None})
