r"""Crank-Nicolson finite differences with Howard policy iteration for the one-factor portfolio HJB.

For gamma != 0 we solve for g = exp(gamma psi), which is linear for a fixed policy pi:
    g_tau = L_pi g,  L_pi g = [a + gamma sigma_r pi'Sigma e1] g_r + sigma_r^2/2 g_rr
                             + gamma [r + pi'eta - (1-gamma)/2 pi'Sigma Sigma' pi] g,   tau = T - t,  g(tau=0) = 1.
For gamma = 0 (Kelly) the hedging term vanishes and h = psi solves a linear PDE with a policy-free source
    h_tau = a h_r + sigma_r^2/2 h_rr + r + max_K {pi'eta - 1/2 pi'Sigma Sigma' pi}.

The policy always maximises pi'eta - (1-gamma)/2 pi'Sigma Sigma' pi + sigma_r (g_r/g) pi'Sigma e1 over the box K.

Boundaries. No exact boundary condition exists for CKLS/CIR, so the upper end (and a Vasicek lower end) uses
log-linear extrapolation, d^2 log g / dr^2 = 0, linearised with the ratio from the previous time level
(linear extrapolation of h when gamma = 0). Where sigma_r vanishes and the drift points into the domain
(r = 0 for CKLS/CIR) the PDE is first order and needs no boundary condition (Fichera); there we keep the
PDE with an upwind difference. Errors are evaluated on an interior region.

``scheme="explicit"`` gives forward Euler, which is stable only for dt <= dr^2 / max sigma_r^2.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import solve_banded

from .market import ThreeAssetMarket, policy_from_gradient, solve_box_qp


@dataclass
class FDMResult:
    market: ThreeAssetMarket
    gamma: float
    T: float
    tau: np.ndarray                 # (n_t + 1,), ascending time-to-horizon
    r: np.ndarray                   # (n_r,)
    u: np.ndarray                   # (n_t + 1, n_r): g (gamma != 0) or psi (gamma = 0)
    lo: object = -np.inf
    hi: object = np.inf
    sup_norm: list = field(default_factory=list)
    howard_iterations: list = field(default_factory=list)

    @property
    def psi(self) -> np.ndarray:
        if self.gamma == 0.0:
            return self.u
        return np.log(np.maximum(self.u, 1e-300)) / self.gamma

    @property
    def g(self) -> np.ndarray:
        return np.ones_like(self.u) if self.gamma == 0.0 else self.u

    @property
    def psi_r(self) -> np.ndarray:
        return np.gradient(self.psi, self.r, axis=1)

    def _interp(self, values, t, r):
        f = RegularGridInterpolator((self.tau, self.r), values, bounds_error=False, fill_value=None)
        tt, rr = np.broadcast_arrays(self.T - np.asarray(t, dtype=float), np.asarray(r, dtype=float))
        return f(np.stack([tt.ravel(), rr.ravel()], -1)).reshape(tt.shape)

    def psi_at(self, t, r):
        return self._interp(self.psi, t, r)

    def g_at(self, t, r):
        return np.exp(self.gamma * self.psi_at(t, r))

    def psi_r_at(self, t, r):
        return self._interp(self.psi_r, t, r)

    def policy(self, t, r) -> dict:
        r = np.asarray(r, dtype=float) + 0.0 * np.asarray(t, dtype=float)
        return policy_from_gradient(self.market, self.gamma, r, self.psi_r_at(t, r), self.lo, self.hi)


def solve_hjb_fdm(market: ThreeAssetMarket, gamma: float, T: float, r_min: float, r_max: float,
                  n_r: int = 201, n_t: int = 400, lo=-np.inf, hi=np.inf, scheme: str = "cn",
                  howard_iters: int = 6, howard_tol: float = 1e-10, record_sup: bool = False) -> FDMResult:
    if gamma >= 1.0:
        raise ValueError("CRRA needs gamma < 1")
    if scheme not in ("cn", "explicit"):
        raise ValueError("scheme must be 'cn' or 'explicit'")
    r = np.linspace(r_min, r_max, n_r)
    dr, dt = r[1] - r[0], T / n_t
    a, sr = market.drift(r), market.sigma_r(r)
    S, eta = market.Sigma(r), market.eta(r)
    Se1 = S[:, :, 0]
    SSt = S @ np.swapaxes(S, -1, -2)
    Q = (1.0 - gamma) * SSt
    s = 0.5 * sr ** 2
    kelly = gamma == 0.0
    degenerate_lo = sr[0] <= 1e-12 and a[0] > 0.0
    if kelly:
        _, H0 = solve_box_qp(eta, Q, lo, hi)
        source = r + H0
    else:
        source = np.zeros(n_r)

    def policy(u):
        if kelly:
            return None
        ratio = np.gradient(u, r) / u
        pi, _ = solve_box_qp(eta + (sr * ratio)[:, None] * Se1, Q, lo, hi)
        return pi

    def operator(pi):
        """Tridiagonal coefficients (lower, main, upper) of L_pi on interior rows."""
        if kelly:
            mu, c = a, np.zeros(n_r)
        else:
            mu = a + gamma * sr * np.einsum("ni,ni->n", pi, Se1)
            quad = np.einsum("ni,nij,nj->n", pi, SSt, pi)
            c = gamma * (r + np.einsum("ni,ni->n", pi, eta) - 0.5 * (1.0 - gamma) * quad)
        low = -mu / (2 * dr) + s / dr ** 2
        main = -2.0 * s / dr ** 2 + c
        up = mu / (2 * dr) + s / dr ** 2
        if degenerate_lo:   # first-order PDE with an upwind (forward) difference
            low[0], main[0], up[0] = 0.0, -mu[0] / dr + c[0], mu[0] / dr
        return low, main, up

    def apply(low, main, up, u):
        out = main * u
        out[1:] += low[1:] * u[:-1]
        out[:-1] += up[:-1] * u[1:]
        return out

    def boundary_rows(u_old):
        """Linear constraints u_0 = c0 u_1 + d0 and u_N = cN u_{N-1} + dN from lagged log-linear extrapolation."""
        if kelly:
            return (1.0, u_old[1] - u_old[2]), (1.0, u_old[-2] - u_old[-3])
        return (u_old[1] / u_old[2], 0.0), (u_old[-2] / u_old[-3], 0.0)

    u = np.zeros(n_r) if kelly else np.ones(n_r)
    U = [u.copy()]
    sup, iters = [float(np.max(np.abs(u)))], []
    for _ in range(n_t):
        (c0, d0), (cN, dN) = boundary_rows(u)
        pi = policy(u)
        for it in range(1 if kelly or scheme == "explicit" else howard_iters):
            low, main, up = operator(pi)
            if scheme == "explicit":
                new = u + dt * (apply(low, main, up, u) + source)
            else:
                rhs = u + 0.5 * dt * apply(low, main, up, u) + dt * source
                ab = np.zeros((3, n_r))
                ab[0, 1:] = -0.5 * dt * up[:-1]
                ab[1] = 1.0 - 0.5 * dt * main
                ab[2, :-1] = -0.5 * dt * low[1:]
                if not degenerate_lo:
                    ab[1, 0], ab[0, 1], rhs[0] = 1.0, -c0, d0
                ab[1, -1], ab[2, -2], rhs[-1] = 1.0, -cN, dN
                new = solve_banded((1, 1), ab, rhs)
            if scheme == "explicit":
                if not degenerate_lo:
                    new[0] = c0 * new[1] + d0
                new[-1] = cN * new[-2] + dN
            if kelly or scheme == "explicit":
                break
            new_pi = policy(0.5 * (u + new)) if np.all(new > 0) else pi
            change = float(np.max(np.abs(new_pi - pi)))
            pi = new_pi
            if change < howard_tol:
                break
        iters.append(it + 1)
        u = new
        U.append(u.copy())
        if record_sup:
            sup.append(float(np.max(np.abs(u))) if np.all(np.isfinite(u)) else np.inf)
    return FDMResult(market, gamma, T, np.linspace(0.0, T, n_t + 1), r, np.array(U), lo, hi,
                     sup if record_sup else [], iters)


def explicit_stability_limit(market: ThreeAssetMarket, r_min: float, r_max: float, n_r: int) -> float:
    """Forward-Euler diffusion limit dt* = dr^2 / max sigma_r^2."""
    r = np.linspace(r_min, r_max, n_r)
    return float((r[1] - r[0]) ** 2 / np.max(market.sigma_r(r)) ** 2)
