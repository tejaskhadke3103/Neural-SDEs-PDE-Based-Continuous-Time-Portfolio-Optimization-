r"""Mean-variance stages: rolling Markowitz, dual-process moment forecasts and Zhou & Li (2000) LQ control.

Stage 1 (single period). max_{pi in K} pi'eta - (lambda/2) pi'C pi with C the covariance of the risky excess
returns, solved by SLSQP with bounds (closed form C^{-1} eta / lambda when the box does not bind).
The bond moments come from conditional short-rate moments E[r_{t+h} | r_t], Var[r_{t+h} | r_t] produced by
Taylor-matched sigmoid networks on dual-process ODE coefficients (Sugishita & Ohkubo 2023) with a
moving origin (see ``DualMomentForecaster``).

Stage 2 (continuous time). Zhou & Li (2000): minimise Var X_T subject to E X_T = mu_target with
deterministic coefficients. The optimal feedback is u*(t, X) = (Sigma Sigma')^{-1} eta (xi h(t) - X) in dollars,
h(t) = exp(-int_t^T r ds), and E X_T = xi (1 - e^{-I}) + x0 e^{int_0^T (r - |theta|^2)}, I = int_0^T |theta|^2.
The efficient frontier is Var X_T = e^{-I} / (1 - e^{-I}) (E X_T - x0 e^{int r})^2.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize
from scipy.special import binom

from src.dual_embedding.dual_odes import DualProcessODE, _as_ckls
from src.dual_embedding.taylor_nn import TaylorSigmoidNet


# --------------------------------------------------------------------------- Markowitz
def markowitz_closed_form(eta, C, risk_aversion: float) -> np.ndarray:
    return np.linalg.solve(np.asarray(C, float), np.asarray(eta, float)) / risk_aversion


def markowitz_weights(eta, C, risk_aversion: float, lo=0.0, hi=1.5, x0=None) -> np.ndarray:
    """SLSQP solution of max_{lo <= w <= hi} w'eta - (lambda/2) w'C w."""
    eta, C = np.asarray(eta, float), np.asarray(C, float)
    n = len(eta)
    lo, hi = np.broadcast_to(lo, n), np.broadcast_to(hi, n)
    x0 = np.clip(markowitz_closed_form(eta, C, risk_aversion), lo, hi) if x0 is None else x0
    scale = 1.0 / max(np.abs(eta).max(), 1e-8)       # keeps the objective O(1) for SLSQP's tolerances
    fun = lambda w: -scale * (w @ eta - 0.5 * risk_aversion * w @ C @ w)
    jac = lambda w: -scale * (eta - risk_aversion * C @ w)
    res = minimize(fun, x0, jac=jac, method="SLSQP", bounds=list(zip(lo, hi)),
                   options={"ftol": 1e-14, "maxiter": 200})
    return np.clip(res.x, lo, hi)


# --------------------------------------------------------------------------- dual-process moment forecaster
class DualMomentForecaster:
    r"""Conditional moments of a CKLS short rate over a horizon h from dual-process ODEs + Taylor sigmoid nets.

    Moving origin: for an origin o > 0 and scale s, x = (r - o)/s has drift kappa (theta - o)/s - kappa x and
    squared diffusion (sigma^2/s^2)(o + s x)^{2 gamma} = (sigma^2/s^2) sum_j C(2 gamma, j) o^{2 gamma - j} s^j x^j,
    a binomial series that converges only for |r - o| < o. The shifted-origin model of Module 2 uses o = theta
    and fails when the rate moves far from theta (2022-2024); here a geometric ladder of origins (ratio 1.5)
    keeps every evaluation point inside the radius of convergence (|r - o| / o <= 0.23); s = o/4 makes the
    coefficients decay like 4^{-l}, which the bounded-weight network matches easily. For each
    origin the dual ODE coefficients at time h of the mean and of the central second moment are matched by
    sigmoid networks, which are then evaluated at x0 = (r_t - o)/s. Rates below the lowest origin are floored at ``r_floor``.
    """

    def __init__(self, params, horizon: float, r_floor: float = 0.002, r_cap: float = 0.10, ratio: float = 1.5,
                 scale: float = 0.25, N: int = 8, n_hidden: int = 3, n_starts: int = 2, seed: int = 42):
        self.kappa, self.theta, self.sigma, self.gamma = _as_ckls(params)
        self.h, self.r_floor, self.ratio, self.scale = float(horizon), float(r_floor), float(ratio), float(scale)
        n_anchor = int(np.ceil(np.log(r_cap / r_floor) / np.log(ratio))) + 1
        self.origins = r_floor * ratio ** np.arange(n_anchor)
        self.N, self.n_hidden, self.n_starts, self.seed = N, n_hidden, n_starts, seed
        self.nets: list[tuple[TaylorSigmoidNet, TaylorSigmoidNet]] = []
        self.fit_cost = []

    def _ode(self, o: float) -> DualProcessODE:
        s = self.scale * o
        j = np.arange(self.N + 1)
        diff = (self.sigma ** 2 / s ** 2) * o ** (2 * self.gamma - j) * s ** j * binom(2 * self.gamma, j)
        drift = np.array([self.kappa * (self.theta - o) / s, -self.kappa])
        return DualProcessODE(drift, diff, self.N)

    def fit(self) -> "DualMomentForecaster":
        """One network for the mean polynomial P1 and one for the central-moment polynomial V = P2 - P1^2.

        Fitting V directly (instead of P2 and P1 separately) avoids the cancellation E[x^2] - E[x]^2:
        V is dominated by its constant term, so a coefficient-matching error is a relative variance error.
        """
        for o in self.origins:
            ode = self._ode(o)
            c1, c2 = ode.solve(1, self.h), ode.solve(2, self.h)
            targets = (c1, c2 - np.convolve(c1, c1)[: self.N + 1])
            pair = []
            for target in targets:
                net = TaylorSigmoidNet(self.n_hidden, self.N).fit(target, n_starts=self.n_starts, seed=self.seed)
                pair.append(net)
                self.fit_cost.append(net.cost)
            self.nets.append(tuple(pair))
        return self

    def moments(self, r):
        """E[r_{t+h} | r_t] and Var[r_{t+h} | r_t] (arrays like r)."""
        r = np.maximum(np.asarray(r, dtype=float), self.r_floor)
        k = np.clip(np.rint(np.log(r / self.r_floor) / np.log(self.ratio)).astype(int), 0, len(self.origins) - 1)
        mean, var = np.empty_like(r), np.empty_like(r)
        for idx in np.unique(k):
            sel = k == idx
            o = self.origins[idx]
            s = self.scale * o
            x0 = (r[sel] - o) / s
            n1, n2 = self.nets[idx]
            mean[sel] = o + s * n1(x0)
            var[sel] = np.maximum(s ** 2 * n2(x0), 0.0)
        return mean, var


# --------------------------------------------------------------------------- Zhou & Li (2000)
@dataclass
class ZhouLiLQ:
    r"""Continuous-time mean-variance policy with deterministic coefficients over [0, T].

    ``rates`` is the (expected) short-rate path on ``t_grid``; eta and Sigma are frozen. The target mean is
    E X_T = x0 (exp(int_0^T r) + target_excess).
    """

    eta: np.ndarray
    Sigma: np.ndarray
    t_grid: np.ndarray
    rates: np.ndarray
    x0: float = 1.0
    target_excess: float = 0.05

    def __post_init__(self):
        self.eta, self.Sigma = np.asarray(self.eta, float), np.asarray(self.Sigma, float)
        SSt = self.Sigma @ self.Sigma.T
        self.direction = np.linalg.solve(SSt, self.eta)            # (Sigma Sigma')^{-1} eta
        self.theta_sq = float(self.eta @ self.direction)           # |theta|^2
        T = self.t_grid[-1] - self.t_grid[0]
        cum = cumulative_trapezoid(self.rates, self.t_grid, initial=0.0)
        self.int_r_to_T = cum[-1] - cum                            # int_t^T r ds
        self.I = self.theta_sq * T
        growth = np.exp(self.int_r_to_T[0])
        self.mu_target = self.x0 * (growth + self.target_excess)
        self.xi = (self.mu_target - self.x0 * growth * np.exp(-self.I)) / (1.0 - np.exp(-self.I))
        self.T = T

    def h(self, t):
        return np.exp(-np.interp(t, self.t_grid, self.int_r_to_T))

    def dollar_control(self, t, X):
        return self.direction * (self.xi * self.h(t) - X)

    def weights(self, t, X, lo=-np.inf, hi=np.inf) -> np.ndarray:
        """Wealth fractions u/X; zero once X >= xi h(t) (the bliss point), clipped to the box."""
        if X <= 0:
            return np.zeros(2)
        gap = self.xi * self.h(t) - X
        if gap <= 0:
            return np.zeros(2)
        return np.clip(self.direction * gap / X, lo, hi)

    def expected_terminal(self) -> float:
        growth = np.exp(self.int_r_to_T[0])
        return float(self.xi * (1.0 - np.exp(-self.I)) + self.x0 * growth * np.exp(-self.I))

    def terminal_variance(self) -> float:
        return float(frontier_variance(self.expected_terminal(), self.x0, self.int_r_to_T[0], self.I))


def frontier_variance(mean_terminal, x0: float, int_r: float, I: float):
    """Zhou-Li efficient frontier Var X_T = e^{-I}/(1 - e^{-I}) (E X_T - x0 e^{int r})^2."""
    return np.exp(-I) / (1.0 - np.exp(-I)) * (np.asarray(mean_terminal) - x0 * np.exp(int_r)) ** 2
