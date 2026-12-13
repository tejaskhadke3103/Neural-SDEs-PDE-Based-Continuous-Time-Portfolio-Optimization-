r"""Yield-curve shape dynamics and the tradeable rolling bond.

Dynamic Nelson-Siegel (Diebold & Li 2006)
-----------------------------------------
y_t(tau) = L_t + S_t (1 - e^{-lam tau}) / (lam tau) + C_t [(1 - e^{-lam tau}) / (lam tau) - e^{-lam tau}],
with tau in months and lam = 0.0609. Cross-sectional OLS at each date gives beta_t = (L, S, C).
A VAR(1) on beta_t is then mapped to an equivalent continuous-time vector OU process
d beta = K (mu - beta) dt + Sigma dW, with Phi = expm(-K dt).

Rolling constant-maturity bond
------------------------------
An untradeable short-rate factor becomes a tradeable asset by holding a zero-coupon bond of fixed
time to maturity tau_B, rebalanced continuously. Under the physical measure P, with a market price
of interest-rate risk lambda_r < 0:
    dP/P = (r + eta^B) dt - B(tau_B) sigma_r(r) dW^r.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import linalg, optimize

from .short_rates import CIRParams, VasicekParams, cir_B, cir_yield, vasicek_B, vasicek_yield

NS_LAMBDA = 0.0609


def nelson_siegel_loadings(tau_months, lam: float = NS_LAMBDA) -> np.ndarray:
    """(n_maturities, 3) loading matrix with columns [level, slope, curvature]."""
    tau = np.atleast_1d(np.asarray(tau_months, dtype=float))
    x = lam * tau
    slope = -np.expm1(-x) / x
    curvature = slope - np.exp(-x)
    return np.column_stack([np.ones_like(tau), slope, curvature])


# ---------------------------------------------------------------------------
# Dynamic Nelson-Siegel
# ---------------------------------------------------------------------------
@dataclass
class DNSFit:
    factors: pd.DataFrame          # columns L, S, C
    fitted: pd.DataFrame           # model yields
    rmse_bp: pd.Series             # per-maturity fit RMSE in basis points
    var_const: np.ndarray          # c in beta_{t+1} = c + Phi beta_t + eps
    var_phi: np.ndarray            # Phi
    var_cov: np.ndarray            # Cov(eps)
    ou_kappa: np.ndarray           # K
    ou_mean: np.ndarray            # mu
    ou_vol: np.ndarray             # Cholesky factor of the instantaneous covariance
    dt: float


class DynamicNelsonSiegel:
    def __init__(self, maturities_months, lam: float = NS_LAMBDA):
        self.maturities_months = np.asarray(maturities_months, dtype=float)
        self.lam = lam
        self.loadings = nelson_siegel_loadings(self.maturities_months, lam)

    def extract_factors(self, yields: pd.DataFrame) -> pd.DataFrame:
        """Cross-sectional OLS at every date (one least-squares solve with many right-hand sides)."""
        coef, *_ = np.linalg.lstsq(self.loadings, yields.to_numpy().T, rcond=None)
        return pd.DataFrame(coef.T, index=yields.index, columns=["L", "S", "C"])

    def yields_from_factors(self, factors, tau_months=None) -> np.ndarray:
        load = self.loadings if tau_months is None else nelson_siegel_loadings(tau_months, self.lam)
        return np.asarray(factors) @ load.T

    def fit(self, yields: pd.DataFrame, dt: float) -> DNSFit:
        factors = self.extract_factors(yields)
        fitted = pd.DataFrame(self.yields_from_factors(factors.to_numpy()), index=yields.index, columns=yields.columns)
        rmse_bp = np.sqrt(((fitted - yields) ** 2).mean()) * 1e4
        B = factors.to_numpy()
        X = np.column_stack([np.ones(len(B) - 1), B[:-1]])
        coef, *_ = np.linalg.lstsq(X, B[1:], rcond=None)
        c, phi = coef[0], coef[1:].T
        resid = B[1:] - X @ coef
        Q = resid.T @ resid / (len(resid) - 4)
        kappa, mu, vol = var_to_ou(c, phi, Q, dt)
        return DNSFit(factors, fitted, rmse_bp, c, phi, Q, kappa, mu, vol, dt)

    @staticmethod
    def simulate(fit: DNSFit, beta0, n_steps: int, n_paths: int, seed=None) -> np.ndarray:
        """Exact VAR(1) simulation of factor paths, shape (n_paths, n_steps + 1, 3)."""
        rng = np.random.default_rng(seed)
        chol = np.linalg.cholesky(fit.var_cov + 1e-14 * np.eye(3))
        out = np.empty((n_paths, n_steps + 1, 3))
        out[:, 0] = beta0
        for k in range(n_steps):
            out[:, k + 1] = fit.var_const + out[:, k] @ fit.var_phi.T + rng.standard_normal((n_paths, 3)) @ chol.T
        return out


def var_to_ou(c: np.ndarray, phi: np.ndarray, Q: np.ndarray, dt: float):
    r"""Map a VAR(1) to a vector OU process: K = -logm(Phi) / dt, mu = (I - Phi)^{-1} c.

    The instantaneous covariance V solves the exact integrated-covariance identity
    Q = int_0^dt e^{-Ks} V e^{-K's} ds. For daily data this is V = Q / dt to O(dt), and it is
    refined with one Lyapunov-equation correction. Returns (K, mu, chol(V)).
    """
    K = np.real(linalg.logm(phi)) / (-dt)
    mu = np.linalg.solve(np.eye(len(c)) - phi, c)
    V = Q / dt
    # Stationary covariance: K Sinf + Sinf K' = V and Q = Sinf - Phi Sinf Phi'. Solve the discrete Lyapunov
    # equation for Sinf, then recover V.
    try:
        S_inf = linalg.solve_discrete_lyapunov(phi, Q)
        V_exact = K @ S_inf + S_inf @ K.T
        if np.all(np.linalg.eigvalsh(0.5 * (V_exact + V_exact.T)) > 0):
            V = 0.5 * (V_exact + V_exact.T)
    except (np.linalg.LinAlgError, ValueError):
        pass
    vol = np.linalg.cholesky(V + 1e-14 * np.eye(len(c)))
    return K, mu, vol


# ---------------------------------------------------------------------------
# Rolling constant-maturity bond
# ---------------------------------------------------------------------------
@dataclass
class RollingBond:
    r"""Constant time-to-maturity zero-coupon bond on a Vasicek, CIR or CKLS short rate.

    ``model`` is ``"vasicek"`` (sigma_r = sigma) or ``"cir"`` (sigma_r = sigma sqrt(r)). CKLS reuses the
    Vasicek duration B(tau_B) as a first-order (affine) approximation with sigma_r = sigma r^gamma.
    """

    model: str
    params: object
    lambda_r: float
    tau_b: float = 5.0

    def B(self, tau=None) -> float:
        tau = self.tau_b if tau is None else tau
        if self.model == "cir":
            return float(cir_B(self.params, tau, self.lambda_r))
        kappa = self.params.kappa
        return float(vasicek_B(kappa, tau))

    def sigma_r(self, r):
        return self.params.diffusion(r)

    def excess_return(self, r):
        r"""eta^B(r) = -lambda_r B(tau_B) sigma_r(r) (Vasicek); -lambda_r B sigma r for CIR."""
        r = np.asarray(r, dtype=float)
        if self.model == "cir":
            return -self.lambda_r * self.B() * self.params.sigma * np.maximum(r, 0.0)
        return -self.lambda_r * self.B() * self.sigma_r(r)

    def volatility(self, r):
        """Signed loading of dP/P on dW^r: -B(tau_B) sigma_r(r)."""
        return -self.B() * self.sigma_r(r)

    def simulate_index(self, r_path: np.ndarray, dW: np.ndarray, dt: float, p0: float = 1.0) -> np.ndarray:
        """Exact log-Euler total-return index driven by a given short-rate path and its Brownian increments."""
        r = r_path[:-1]
        vol = self.volatility(r)
        log_ret = (r + self.excess_return(r) - 0.5 * vol ** 2) * dt + vol * dW
        return p0 * np.exp(np.concatenate([[0.0], np.cumsum(log_ret)]))

    def returns_from_yields(self, short_rate: pd.Series, bond_yield: pd.Series, dt: float) -> pd.Series:
        r"""Realised daily log return of a constant-maturity zero from observed yields.

        log P_t = -tau y_t; holding one day and rolling back to tau gives
        R_t = -tau_B (y_{t+1} - y_t) + y_t dt (carry), to first order.
        """
        dy = bond_yield.diff().shift(-1)
        return (-self.tau_b * dy + bond_yield * dt).dropna()


def calibrate_lambda_vasicek(params: VasicekParams, short_rate: np.ndarray, long_yield: np.ndarray, tau: float) -> float:
    """Pick lambda_r so the average model-implied tau-year yield matches the observed average (time-series moment)."""
    target = float(np.mean(long_yield))

    def gap(lam):
        return float(np.mean(vasicek_yield(params, short_rate, tau, lam)) - target)

    try:
        return float(optimize.brentq(gap, -5.0, 5.0))
    except ValueError:
        return float(optimize.minimize_scalar(lambda l: gap(l) ** 2, bounds=(-5.0, 5.0), method="bounded").x)


def calibrate_lambda_cir(params: CIRParams, short_rate: np.ndarray, long_yield: np.ndarray, tau: float) -> float:
    target = float(np.mean(long_yield))
    lower = -(params.kappa / params.sigma) + 1e-3  # keeps kappa_Q > 0

    def gap(lam):
        return float(np.mean(cir_yield(params, np.maximum(short_rate, 0.0), tau, lam)) - target)

    try:
        return float(optimize.brentq(gap, lower, 20.0))
    except ValueError:
        return float(optimize.minimize_scalar(lambda l: gap(l) ** 2, bounds=(lower, 20.0), method="bounded").x)
