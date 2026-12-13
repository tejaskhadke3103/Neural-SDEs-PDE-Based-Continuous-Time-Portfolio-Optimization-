r"""Single-hidden-layer sigmoid network trained by exact Taylor-coefficient matching.

Network: M_hat(x) = sum_i q_i sigma(r_i x + s_i), sigma(z) = 1 / (1 + e^{-z}).

Taylor expanding sigma around z = 0 up to order N gives the network's power-series coefficients
    P_NN(l; q, r, s) = sum_{k=l}^{N} sum_i sigma^{(k)}(0) / (l! (k-l)!) q_i r_i^l s_i^{k-l},  l = 0..N
(Sugishita & Ohkubo 2023, Eq. 19 in one dimension). Training minimises
    C(q, r, s) = sum_l (P^{(m)}(l, t) - P_NN(l; q, r, s))^2
with scipy.optimize.least_squares. No Monte Carlo sample and no backpropagation data set is used.

Exact sigmoid derivatives
-------------------------
sigma' = sigma (1 - sigma), so every derivative is a polynomial in u = sigma(z):
p_0(u) = u and p_{k+1}(u) = u (1 - u) p_k'(u), giving sigma^{(k)}(0) = p_k(1/2). Integer
coefficients and exact rational evaluation at u = 1/2 give machine-precision values with no finite
differences.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from math import factorial

import numpy as np
from scipy.optimize import least_squares


def sigmoid_derivative_polynomials(N: int) -> list[list[int]]:
    """Integer coefficient lists (ascending powers of u) of p_0..p_N."""
    polys = [[0, 1]]
    for _ in range(N):
        p = polys[-1]
        dp = [k * p[k] for k in range(1, len(p))]          # p'(u)
        u_dp = [0] + dp                                     # u p'(u)
        u2_dp = [0, 0] + dp                                 # u^2 p'(u)
        length = max(len(u_dp), len(u2_dp))
        nxt = [(u_dp[i] if i < len(u_dp) else 0) - (u2_dp[i] if i < len(u2_dp) else 0) for i in range(length)]
        polys.append(nxt)
    return polys


def sigmoid_derivatives_at_zero(N: int) -> np.ndarray:
    """sigma^{(k)}(0) for k = 0..N, evaluated exactly in rational arithmetic."""
    half = Fraction(1, 2)
    values = []
    for p in sigmoid_derivative_polynomials(N):
        values.append(float(sum(Fraction(c) * half ** i for i, c in enumerate(p))))
    return np.array(values)


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=float)))


@dataclass
class TaylorSigmoidNet:
    n_hidden: int = 6
    N: int = 12
    q: np.ndarray = field(default=None, repr=False)
    r: np.ndarray = field(default=None, repr=False)
    s: np.ndarray = field(default=None, repr=False)
    cost: float = float("nan")
    n_evaluations: int = 0

    def __post_init__(self):
        d = sigmoid_derivatives_at_zero(self.N)
        # C[l, p] = sigma^(l+p)(0) / (l! p!) for l + p <= N, so P_NN(l) = sum_i q_i r_i^l sum_p C[l,p] s_i^p.
        C = np.zeros((self.N + 1, self.N + 1))
        for l in range(self.N + 1):
            for p in range(self.N + 1 - l):
                C[l, p] = d[l + p] / (factorial(l) * factorial(p))
        self._C = C
        self._dC = C[:, 1:] * np.arange(1, self.N + 1)[None, :]
        self._sigma_derivs = d
        self._lpow = np.arange(self.N + 1)[:, None]

    # ----------------------------------------------------------- Taylor map
    def _unpack(self, theta):
        h = self.n_hidden
        return theta[:h], theta[h:2 * h], theta[2 * h:]

    def _S(self, s):
        """S[l, i] = sum_p C[l,p] s_i^p and dS/ds_i (both (N+1, n_hidden))."""
        powers = s[None, :] ** self._lpow  # powers[p, i] = s_i^p
        return self._C @ powers, self._dC @ powers[:-1]

    def taylor_coefficients(self, theta=None) -> np.ndarray:
        q, r, s = self._unpack(self.params if theta is None else theta)
        S, _ = self._S(s)
        rl = r[None, :] ** np.arange(self.N + 1)[:, None]
        return (rl * S) @ q

    def _jacobian(self, theta):
        q, r, s = self._unpack(theta)
        S, dS = self._S(s)
        ls = np.arange(self.N + 1)[:, None]
        rl = r[None, :] ** ls
        rl_minus = np.where(ls > 0, ls * r[None, :] ** np.maximum(ls - 1, 0), 0.0)
        J_q = rl * S
        J_r = q[None, :] * rl_minus * S
        J_s = q[None, :] * rl * dS
        return -np.hstack([J_q, J_r, J_s])

    @property
    def params(self) -> np.ndarray:
        return np.concatenate([self.q, self.r, self.s])

    # ------------------------------------------------------------- training
    def fit(self, target: np.ndarray, n_starts: int = 20, seed: int = 42, init_range: float = 1.0,
            weight_bound: float | None = 1.0) -> "TaylorSigmoidNet":
        """Multi-start least squares from U[-1, 1) initial weights (as in the paper), keeping the best cost.

        ``weight_bound`` box-constrains the hidden weights and biases, |r_i|, |s_i| <= bound. The
        truncated sigmoid Taylor series has radius of convergence pi (poles at z = +-i pi). With
        unconstrained biases the optimiser can match all N+1 coefficients exactly with |s_i| > pi,
        and then the matched polynomial no longer describes the actual network.
        """
        target = np.asarray(target, dtype=float)
        if target.shape != (self.N + 1,):
            raise ValueError(f"target must have shape ({self.N + 1},)")
        rng = np.random.default_rng(seed)
        best, nfev = None, 0
        h = self.n_hidden
        if weight_bound is None:
            bounds = (-np.inf, np.inf)
        else:
            lo = np.concatenate([np.full(h, -np.inf), np.full(2 * h, -weight_bound)])
            bounds = (lo, -lo)

        def residual(theta):
            return target - self.taylor_coefficients(theta)

        for _ in range(n_starts):
            theta0 = rng.uniform(-init_range, init_range, 3 * h)
            if weight_bound is not None:
                theta0[h:] = np.clip(theta0[h:], -0.999 * weight_bound, 0.999 * weight_bound)
            # 'trf' also handles the under-determined case 3 * n_hidden > N + 1, where 'lm' refuses to run.
            sol = least_squares(residual, theta0, jac=self._jacobian, method="trf", bounds=bounds,
                                xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=2_000)
            nfev += sol.nfev
            if best is None or sol.cost < best.cost:
                best = sol
        self.q, self.r, self.s = (np.array(v) for v in self._unpack(best.x))
        self.cost = float(2.0 * best.cost)  # least_squares reports 0.5 * sum(res^2)
        self.n_evaluations = nfev
        return self

    # ------------------------------------------------------------ inference
    def __call__(self, x0) -> np.ndarray:
        x0 = np.asarray(x0, dtype=float)
        return sigmoid(np.multiply.outer(x0, self.r) + self.s) @ self.q
