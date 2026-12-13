r"""Backward Kolmogorov (dual-process) moment ODEs in a monomial basis.

Following Sugishita & Ohkubo (2023), the m-th conditional moment
M^{(m)}(x_0, t) = E[x_t^m | x_0] equals phi(x_0, t), where d phi / dt = L^dagger phi and phi(x, 0) = x^m.
Expanding phi(x, t) = sum_n P^{(m)}(n, t) x^n turns the PDE into a linear ODE system for the
coefficients P^{(m)}(n, t).

For a polynomial drift a(x) = sum_i a_i x^i and squared diffusion b(x) = sum_j b_j x^j, the generator
L^dagger = a(x) d/dx + b(x)/2 d^2/dx^2 maps x^k to
    sum_i a_i k x^{k-1+i} + (1/2) sum_j b_j k (k-1) x^{k-2+j},
so the coefficient of x^n receives a_i (n+1-i) P(n+1-i) + (1/2) b_j (n+2-j)(n+1-j) P(n+2-j).

Shifted origin (extension of the paper)
---------------------------------------
For short rates the interesting inputs sit near the long-run mean theta, far from r = 0, where a
Taylor-type embedding is least accurate. Ito's lemma with y = (r - theta) / s_y gives
    dy = -kappa y dt + (sigma / s_y)(s_y y + theta)^gamma dW,
    b(y) = (sigma^2 / s_y^2)(s_y y + theta)^{2 gamma} = sum_j c_j y^j,
    c_j = (sigma^2 / s_y^2) theta^{2 gamma - j} s_y^j binom(2 gamma, j).
The series stops at J = 2 gamma for Vasicek (J=0), CIR (J=1) and CKLS with gamma = 1.5 (J=3). For
fractional gamma it is a convergent binomial series for |r - theta| < theta, truncated at J = N.
The default scale s_y is the local stationary standard deviation sigma theta^gamma / sqrt(2 kappa),
which makes every c_j of order one and keeps high-order Taylor coefficients well conditioned.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.special import binom

from src.sde_models.short_rates import CIRParams, CKLSParams, VasicekParams


def generator_matrix(drift_coeffs, diffusion_sq_coeffs, N: int) -> np.ndarray:
    """(N+1) x (N+1) matrix A with dP/dt = A P for the truncated monomial basis {x^0, ..., x^N}."""
    A = np.zeros((N + 1, N + 1))
    for n in range(N + 1):
        for i, a_i in enumerate(drift_coeffs):
            k = n + 1 - i
            if a_i != 0.0 and 0 <= k <= N:
                A[n, k] += a_i * k
        for j, b_j in enumerate(diffusion_sq_coeffs):
            k = n + 2 - j
            if b_j != 0.0 and 0 <= k <= N:
                A[n, k] += 0.5 * b_j * k * (k - 1)
    return A


@dataclass
class DualProcessODE:
    """Truncated dual-process system for a 1-D polynomial SDE."""

    drift_coeffs: np.ndarray
    diffusion_sq_coeffs: np.ndarray
    N: int = 12

    def __post_init__(self):
        self.drift_coeffs = np.asarray(self.drift_coeffs, dtype=float)
        self.diffusion_sq_coeffs = np.asarray(self.diffusion_sq_coeffs, dtype=float)
        self.A = generator_matrix(self.drift_coeffs, self.diffusion_sq_coeffs, self.N)

    def solve(self, m: int, t, method: str = "RK45", rtol: float = 1e-11, atol: float = 1e-13) -> np.ndarray:
        """P^{(m)}(n, t) for n = 0..N. A scalar ``t`` gives shape (N+1,); an array gives (len(t), N+1)."""
        if m > self.N:
            raise ValueError("moment order m must not exceed the cutoff N")
        p0 = np.zeros(self.N + 1)
        p0[m] = 1.0
        times = np.atleast_1d(np.asarray(t, dtype=float))
        if np.all(times == 0.0):
            out = np.tile(p0, (len(times), 1))
        else:
            extra = {"jac": self.A} if method in {"Radau", "BDF", "LSODA"} else {}
            sol = solve_ivp(lambda _, p: self.A @ p, (0.0, float(times.max())), p0, method=method,
                            t_eval=np.sort(times), rtol=rtol, atol=atol, **extra)
            if not sol.success:
                raise RuntimeError(sol.message)
            order = np.argsort(np.argsort(times))
            out = sol.y.T[order]
        return out[0] if np.ndim(t) == 0 else out

    def solve_expm(self, m: int, t: float) -> np.ndarray:
        """Matrix-exponential solution, used to cross-check the ODE integrator."""
        p0 = np.zeros(self.N + 1)
        p0[m] = 1.0
        return expm(self.A * t) @ p0

    @staticmethod
    def evaluate(coeffs: np.ndarray, x0) -> np.ndarray:
        """sum_n P(n) x0^n."""
        return np.polynomial.polynomial.polyval(np.asarray(x0, dtype=float), coeffs)


# ---------------------------------------------------------------------------
# Short-rate specialisations
# ---------------------------------------------------------------------------
def _as_ckls(params) -> tuple[float, float, float, float]:
    """(kappa, theta, sigma, gamma) for Vasicek, CIR or CKLS parameters."""
    if isinstance(params, VasicekParams):
        return params.kappa, params.theta, params.sigma, 0.0
    if isinstance(params, CIRParams):
        return params.kappa, params.theta, params.sigma, 0.5
    if isinstance(params, CKLSParams):
        return params.kappa, params.theta, params.sigma, params.gamma
    raise TypeError(f"unsupported parameter type {type(params).__name__}")


def default_scale(params) -> float:
    kappa, theta, sigma, gamma = _as_ckls(params)
    return float(sigma * theta ** gamma / np.sqrt(2.0 * kappa))


def shifted_diffusion_coefficients(params, s_y: float, N: int) -> np.ndarray:
    r"""c_j = (sigma^2 / s_y^2) theta^{2 gamma - j} s_y^j binom(2 gamma, j), j = 0..J."""
    _, theta, sigma, gamma = _as_ckls(params)
    two_g = 2.0 * gamma
    J = int(round(two_g)) if abs(two_g - round(two_g)) < 1e-12 else N
    j = np.arange(min(J, N) + 1)
    return (sigma ** 2 / s_y ** 2) * theta ** (two_g - j) * s_y ** j * binom(two_g, j)


@dataclass
class ShortRateDualModel:
    r"""Moment embedding of a short-rate SDE in shifted (around theta) or unshifted (around 0) coordinates.

    Coordinates: x = (r - origin) / scale, with origin = theta (shifted) or 0 (unshifted).
    """

    params: object
    N: int = 12
    shifted: bool = True
    scale: float | None = None

    def __post_init__(self):
        kappa, theta, sigma, gamma = _as_ckls(self.params)
        self.kappa, self.theta, self.sigma, self.gamma = kappa, theta, sigma, gamma
        self.scale = default_scale(self.params) if self.scale is None else float(self.scale)
        s = self.scale
        if self.shifted:
            self.origin = theta
            drift = np.array([0.0, -kappa])
            diff = shifted_diffusion_coefficients(self.params, s, self.N)
        else:
            self.origin = 0.0
            drift = np.array([kappa * theta / s, -kappa])
            two_g = 2.0 * gamma
            if abs(two_g - round(two_g)) > 1e-12:
                raise ValueError("unshifted embedding needs an integer 2*gamma: r^(2 gamma) is not analytic at r = 0")
            diff = np.zeros(int(round(two_g)) + 1)
            diff[-1] = sigma ** 2 * s ** (two_g - 2.0)
        self.ode = DualProcessODE(drift, diff, self.N)

    def to_state(self, r):
        return (np.asarray(r, dtype=float) - self.origin) / self.scale

    def coefficients(self, m: int, t: float, method: str = "RK45") -> np.ndarray:
        return self.ode.solve(m, t, method=method)

    def state_moment(self, x0, m: int, t: float) -> np.ndarray:
        return DualProcessODE.evaluate(self.coefficients(m, t), x0)

    def raw_moments(self, r0, t: float) -> tuple[np.ndarray, np.ndarray]:
        r"""E[r_t | r_0] and E[r_t^2 | r_0] reconstructed from the state moments.

        E[r] = o + s M1 and E[r^2] = o^2 + 2 o s M1 + s^2 M2, with origin o and scale s.
        """
        x0 = self.to_state(r0)
        m1 = self.state_moment(x0, 1, t)
        m2 = self.state_moment(x0, 2, t)
        o, s = self.origin, self.scale
        return o + s * m1, o ** 2 + 2.0 * o * s * m1 + s ** 2 * m2
