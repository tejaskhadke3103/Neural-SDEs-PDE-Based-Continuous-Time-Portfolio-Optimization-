r"""Three-asset market (cash, rolling zero-coupon bond, equity) and the closed-form HJB benchmarks.

Short rate          dr = kappa (theta - r) dt + sigma_r(r) dW^r          (Vasicek, CKLS or CIR)
Rolling 5y zero     dP/P = (r + eta_B(r)) dt - B(tau_B) sigma_r(r) dW^r
Equity              dS/S = (r + eta_S) dt + sigma_S (rho dW^r + sqrt(1 - rho^2) dW^perp)

Volatility matrix (rows = [bond, equity], columns = shocks [W^r, W^perp]):
    Sigma(r) = [[-B sigma_r(r), 0], [sigma_S rho, sigma_S sqrt(1 - rho^2)]].
B defaults to the model duration B(tau_B); ``duration`` overrides it with an effective loading, e.g. one
calibrated to the realised volatility of the bond (one-factor models understate long-yield volatility).

CRRA utility U(x) = (x^gamma - 1)/gamma (log utility at gamma = 0). Writing V = x^gamma e^{gamma psi}/gamma - 1/gamma
the HJB equation reduces, for every gamma < 1 including the Kelly limit, to

    psi_t + a psi_r + sigma_r^2/2 (psi_rr + gamma psi_r^2) + r
        + sup_{pi in K} { pi'eta - (1-gamma)/2 pi'Sigma Sigma' pi + gamma sigma_r psi_r pi'Sigma e_1 } = 0,  psi(T) = 0.

psi is the certainty-equivalent log return to the horizon: CE(t, x, r) = x exp(psi). The spec's g is
g = exp(gamma psi), with g(T) = 1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.integrate import cumulative_trapezoid

from src.sde_models.short_rates import CIRParams, CKLSParams, VasicekParams, cir_B, vasicek_B

_BIG = 1e6       # finite stand-in for an infinite position bound
_TINY = 1e-300


def _relu(x):
    return torch.clamp(x, min=0.0) if torch.is_tensor(x) else np.maximum(x, 0.0)


@dataclass
class ThreeAssetMarket:
    """Coefficients of the cash / rolling-bond / equity market. Works on numpy arrays and torch tensors."""

    params: object          # VasicekParams | CKLSParams | CIRParams
    lambda_r: float         # market price of interest-rate risk (lambda_r < 0 gives a positive term premium)
    eta_s: float            # equity excess return
    sigma_s: float
    rho: float              # instantaneous correlation of equity with W^r
    tau_b: float = 5.0
    duration: float | None = None   # effective rate loading of the bond; default B(tau_B) from the model

    def __post_init__(self):
        if isinstance(self.params, VasicekParams):
            self.model = "vasicek"
        elif isinstance(self.params, CKLSParams):
            self.model = "ckls"
        elif isinstance(self.params, CIRParams):
            self.model = "cir"
        else:
            raise TypeError(f"unsupported short-rate parameters {type(self.params).__name__}")
        self.kappa = float(self.params.kappa)
        self.theta = float(self.params.theta)
        self.sigma = float(self.params.sigma)
        if self.duration is not None:
            self.B_bond = float(self.duration)
        elif self.model == "cir":
            self.B_bond = float(cir_B(self.params, self.tau_b, self.lambda_r))
        else:
            self.B_bond = float(vasicek_B(self.kappa, self.tau_b))
        self.rho_perp = float(np.sqrt(1.0 - self.rho ** 2))

    # ----------------------------------------------------------------- state coefficients
    def drift(self, r):
        return self.kappa * (self.theta - r)

    def sigma_r(self, r):
        if self.model == "vasicek":
            return self.sigma + 0.0 * r
        if self.model == "ckls":
            return self.sigma * _relu(r) ** self.params.gamma
        return self.sigma * _relu(r) ** 0.5

    def eta(self, r, eta_s=None):
        """Excess returns [eta_B(r), eta_S], shape r.shape + (2,)."""
        eta_s = self.eta_s if eta_s is None else eta_s
        if self.model == "cir":
            eta_b = -self.lambda_r * self.B_bond * self.sigma * _relu(r)
        else:
            eta_b = -self.lambda_r * self.B_bond * self.sigma_r(r)
        stack = torch.stack if torch.is_tensor(r) else np.stack
        return stack([eta_b, eta_s + 0.0 * r], -1)

    def Sigma(self, r):
        """Asset volatility matrix, shape r.shape + (2, 2)."""
        s_r = self.sigma_r(r)
        zero = 0.0 * r
        stack = torch.stack if torch.is_tensor(r) else np.stack
        row_b = stack([-self.B_bond * s_r, zero], -1)
        row_s = stack([zero + self.sigma_s * self.rho, zero + self.sigma_s * self.rho_perp], -1)
        return stack([row_b, row_s], -2)

    def theta_vec(self, r=None):
        """Market price of risk Sigma^{-1} eta (constant for Vasicek)."""
        th1 = self.lambda_r
        th2 = (self.eta_s / self.sigma_s - self.rho * th1) / self.rho_perp
        return np.array([th1, th2])

    def merton(self, gamma: float, r):
        """Myopic (Merton) demand (1/(1-gamma)) (Sigma Sigma')^{-1} eta, shape r.shape + (2,)."""
        r = np.asarray(r, dtype=float)
        S, eta = self.Sigma(r), self.eta(r)
        return np.linalg.solve(S @ np.swapaxes(S, -1, -2), eta[..., None])[..., 0] / (1.0 - gamma)


# --------------------------------------------------------------------------- box QP
def solve_box_qp(b, Q, lo, hi):
    r"""Exact maximiser of b'pi - 1/2 pi'Q pi over the box lo <= pi <= hi (2 assets, Q positive semidefinite).

    Vectorised over leading dimensions; numpy or torch in, same type out. A concave quadratic on a
    rectangle attains its maximum either at the (feasible) unconstrained optimum or on one of the four
    edges, where the 1-D optimum is the clipped stationary point (corners included). We evaluate all
    five candidates and keep the best: no iteration, no tolerance.
    Returns (pi, value).
    """
    as_numpy = not torch.is_tensor(b)
    if as_numpy:
        b, Q = torch.from_numpy(np.array(b, dtype=float)), torch.from_numpy(np.array(Q, dtype=float))
    Q = Q.to(b.dtype)
    lo = torch.broadcast_to(torch.as_tensor(lo, dtype=b.dtype).clamp(-_BIG, _BIG), b.shape)
    hi = torch.broadcast_to(torch.as_tensor(hi, dtype=b.dtype).clamp(-_BIG, _BIG), b.shape)
    b1, b2 = b[..., 0], b[..., 1]
    q11, q12, q22 = Q[..., 0, 0].clamp(min=_TINY), Q[..., 0, 1], Q[..., 1, 1].clamp(min=_TINY)
    l1, l2, h1, h2 = lo[..., 0], lo[..., 1], hi[..., 0], hi[..., 1]

    def clip(x, a, c):
        return torch.minimum(torch.maximum(x, a), c)

    det = q11 * q22 - q12 ** 2
    p1 = (q22 * b1 - q12 * b2) / det
    p2 = (q11 * b2 - q12 * b1) / det
    tol = 1e-12
    interior = (det > 1e-14 * q11 * q22) & torch.isfinite(p1) & torch.isfinite(p2) & \
        (p1 >= l1 - tol) & (p1 <= h1 + tol) & (p2 >= l2 - tol) & (p2 <= h2 + tol)
    cands = [(torch.where(interior, p1, l1), torch.where(interior, p2, l2))]
    for v in (l1, h1):
        cands.append((v, clip((b2 - q12 * v) / q22, l2, h2)))
    for v in (l2, h2):
        cands.append((clip((b1 - q12 * v) / q11, l1, h1), v))
    P1 = torch.stack([c[0] for c in cands])
    P2 = torch.stack([c[1] for c in cands])
    val = b1 * P1 + b2 * P2 - 0.5 * (q11 * P1 ** 2 + 2.0 * q12 * P1 * P2 + q22 * P2 ** 2)
    val = torch.cat([torch.where(interior, val[0], torch.full_like(val[0], -torch.inf))[None], val[1:]])
    best = val.argmax(0, keepdim=True)
    pi = torch.stack([P1.gather(0, best)[0], P2.gather(0, best)[0]], -1)
    value = val.gather(0, best)[0]
    if as_numpy:
        return pi.numpy(), value.numpy()
    return pi, value


def policy_from_gradient(market: ThreeAssetMarket, gamma: float, r, psi_r, lo=-np.inf, hi=np.inf, eta_s=None):
    r"""Optimal weights and their split given the hedging signal psi_r.

    b = eta + gamma sigma_r psi_r Sigma e1, Q = (1-gamma) Sigma Sigma'. Myopic = argmax with psi_r = 0;
    hedge = total - myopic (additive and equal to -(gamma/(1-gamma)) psi_r / B(tau_B) e1 when unconstrained).
    """
    r = np.asarray(r, dtype=float)
    S, eta = market.Sigma(r), market.eta(r, eta_s)
    Q = (1.0 - gamma) * S @ np.swapaxes(S, -1, -2)
    b = eta + (gamma * market.sigma_r(r) * np.asarray(psi_r))[..., None] * S[..., :, 0]
    total, _ = solve_box_qp(b, Q, lo, hi)
    myopic, _ = solve_box_qp(eta, Q, lo, hi)
    return {"total": total, "myopic": myopic, "hedge": total - myopic}


# --------------------------------------------------------------------------- closed forms (Vasicek)
def _require_vasicek(market: ThreeAssetMarket) -> None:
    if market.model != "vasicek":
        raise ValueError("closed-form solutions need a Vasicek short rate")


def korn_kraft_psi(market: ThreeAssetMarket, gamma: float, t, r, T: float):
    r"""Korn & Kraft (2001) unconstrained solution in psi form, valid for every gamma < 1 (gamma = 0 is Kelly).

    psi = B(tau) r + kappa theta I_B + |theta|^2 tau / (2(1-gamma)) + gamma sigma theta_1 I_B / (1-gamma)
          + gamma sigma^2 I_BB / (2(1-gamma)),
    with I_B = int_0^tau B = (tau - B(tau))/kappa and I_BB = int_0^tau B^2.
    At gamma = 0 this is psi = theta tau + (r - theta) B(tau) + |theta|^2 tau / 2.
    """
    _require_vasicek(market)
    k, th, s = market.kappa, market.theta, market.sigma
    tau = T - np.asarray(t, dtype=float)
    Bt = vasicek_B(k, tau)
    I_B = (tau - Bt) / k
    I_BB = (tau - 2.0 * Bt + (1.0 - np.exp(-2.0 * k * tau)) / (2.0 * k)) / k ** 2
    tv = market.theta_vec()
    g1 = 1.0 - gamma
    return (Bt * np.asarray(r, dtype=float) + k * th * I_B + tv @ tv * tau / (2.0 * g1)
            + gamma * s * tv[0] * I_B / g1 + gamma * s ** 2 * I_BB / (2.0 * g1))


def korn_kraft_g(market: ThreeAssetMarket, gamma: float, t, r, T: float):
    """g = exp(gamma psi) = exp(A + D r) with D = gamma B(T - t); identically 1 at gamma = 0."""
    return np.exp(gamma * korn_kraft_psi(market, gamma, t, r, T))


def korn_kraft_policy(market: ThreeAssetMarket, gamma: float, t, T: float, r=None):
    """Myopic, hedging and total demand: hedge = [-(gamma/(1-gamma)) B(T-t)/B(tau_B), 0]."""
    _require_vasicek(market)
    t = np.asarray(t, dtype=float)
    r = market.theta + 0.0 * t if r is None else np.asarray(r, dtype=float) + 0.0 * t
    myopic = market.merton(gamma, r)
    hedge = np.zeros_like(myopic)
    hedge[..., 0] = -(gamma / (1.0 - gamma)) * vasicek_B(market.kappa, T - t) / market.B_bond
    return {"myopic": myopic, "hedge": hedge, "total": myopic + hedge}


def constrained_affine_vasicek(market: ThreeAssetMarket, gamma: float, T: float, lo, hi, n_tau: int = 4001):
    r"""Exact box-constrained Vasicek solution psi_K = A_K(tau) + B(tau) r.

    eta and Sigma do not depend on r, so the r-terms cancel as in the unconstrained case and
    dA_K/dtau = kappa theta B + gamma sigma^2 B^2 / 2 + H_K(B(tau)), H_K = box-QP value with
    b = eta + gamma sigma B Sigma e1. Integrated on a fine tau grid (trapezoid, O(dtau^2)).
    Returns a callable psi(t, r) and the policy function pi(t) (state independent).
    """
    _require_vasicek(market)
    tau = np.linspace(0.0, T, n_tau)
    Bt = vasicek_B(market.kappa, tau)
    r0 = np.zeros(1)
    S, eta = market.Sigma(r0)[0], market.eta(r0)[0]
    Q = (1.0 - gamma) * S @ S.T
    b = eta[None, :] + (gamma * market.sigma * Bt)[:, None] * S[None, :, 0]
    pis, H = solve_box_qp(b, np.broadcast_to(Q, (n_tau, 2, 2)), lo, hi)
    dA = market.kappa * market.theta * Bt + 0.5 * gamma * market.sigma ** 2 * Bt ** 2 + H
    A = cumulative_trapezoid(dA, tau, initial=0.0)

    def psi(t, r):
        tt = T - np.asarray(t, dtype=float)
        return np.interp(tt, tau, A) + vasicek_B(market.kappa, tt) * np.asarray(r, dtype=float)

    def policy(t):
        tt = T - np.asarray(t, dtype=float)
        return np.stack([np.interp(tt, tau, pis[:, 0]), np.interp(tt, tau, pis[:, 1])], -1)

    return psi, policy
