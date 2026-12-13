r"""Short-rate SDE models and their discretisation schemes.

Models
------
* Vasicek (1977):          dr = kappa (theta - r) dt + sigma dW
* Cox-Ingersoll-Ross (1985): dr = kappa (theta - r) dt + sigma sqrt(r) dW
* Hull-White (1990):       dr = [theta(t) - a r] dt + sigma dW
* CKLS (Chan et al. 1992): dr = (alpha + beta r) dt + sigma (r^+)^gamma dW

Every simulator returns ``(times, paths)`` with ``paths`` of shape
``(n_paths, n_steps + 1)``. Closed-form conditional moments and zero-coupon
bond prices are provided wherever they exist, so each scheme can be checked
against an exact benchmark.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


def _rng(seed) -> np.random.Generator:
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def _grid(T: float, n_steps: int) -> tuple[np.ndarray, float]:
    return np.linspace(0.0, T, n_steps + 1), T / n_steps


# ---------------------------------------------------------------------------
# Parameter containers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VasicekParams:
    kappa: float
    theta: float
    sigma: float

    @property
    def stationary_std(self) -> float:
        return self.sigma / np.sqrt(2.0 * self.kappa)

    def diffusion(self, r):
        return np.full_like(np.asarray(r, dtype=float), self.sigma)

    def drift(self, r):
        return self.kappa * (self.theta - np.asarray(r, dtype=float))


@dataclass(frozen=True)
class CIRParams:
    kappa: float
    theta: float
    sigma: float

    @property
    def feller_ratio(self) -> float:
        """2 kappa theta / sigma^2; zero is unattainable when the ratio is at least one."""
        return 2.0 * self.kappa * self.theta / self.sigma ** 2

    @property
    def feller_satisfied(self) -> bool:
        return self.feller_ratio >= 1.0

    def diffusion(self, r):
        return self.sigma * np.sqrt(np.maximum(np.asarray(r, dtype=float), 0.0))

    def drift(self, r):
        return self.kappa * (self.theta - np.asarray(r, dtype=float))


@dataclass(frozen=True)
class CKLSParams:
    alpha: float
    beta: float
    sigma: float
    gamma: float

    @property
    def kappa(self) -> float:
        return -self.beta

    @property
    def theta(self) -> float:
        return -self.alpha / self.beta

    def diffusion(self, r):
        return self.sigma * np.maximum(np.asarray(r, dtype=float), 0.0) ** self.gamma

    def drift(self, r):
        return self.alpha + self.beta * np.asarray(r, dtype=float)


# ---------------------------------------------------------------------------
# Vasicek
# ---------------------------------------------------------------------------
def vasicek_mean(p: VasicekParams, r0, t):
    return p.theta + (np.asarray(r0, dtype=float) - p.theta) * np.exp(-p.kappa * np.asarray(t, dtype=float))


def vasicek_variance(p: VasicekParams, t):
    return p.sigma ** 2 / (2.0 * p.kappa) * (1.0 - np.exp(-2.0 * p.kappa * np.asarray(t, dtype=float)))


def vasicek_B(kappa: float, tau):
    """Bond-price sensitivity B(tau) = (1 - exp(-kappa tau)) / kappa."""
    return (1.0 - np.exp(-kappa * np.asarray(tau, dtype=float))) / kappa


def vasicek_zcb_price(p: VasicekParams, r, tau, lambda_r: float = 0.0):
    r"""Zero-coupon bond price exp(A(tau) - B(tau) r).

    The market price of risk ``lambda_r`` shifts the risk-neutral mean level to
    theta_Q = theta - lambda_r sigma / kappa (lambda_r < 0 gives a positive term premium).
    """
    tau = np.asarray(tau, dtype=float)
    B = vasicek_B(p.kappa, tau)
    theta_q = p.theta - lambda_r * p.sigma / p.kappa
    A = (theta_q - p.sigma ** 2 / (2.0 * p.kappa ** 2)) * (B - tau) - p.sigma ** 2 * B ** 2 / (4.0 * p.kappa)
    return np.exp(A - B * np.asarray(r, dtype=float))


def vasicek_yield(p: VasicekParams, r, tau, lambda_r: float = 0.0):
    return -np.log(vasicek_zcb_price(p, r, tau, lambda_r)) / np.asarray(tau, dtype=float)


def simulate_vasicek(p: VasicekParams, r0: float, T: float, n_steps: int, n_paths: int,
                     scheme: str = "exact", seed=None, normals: np.ndarray | None = None):
    """Simulate Vasicek paths with the exact Gaussian AR(1) transition or Euler-Maruyama."""
    times, dt = _grid(T, n_steps)
    z = _rng(seed).standard_normal((n_paths, n_steps)) if normals is None else normals
    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = r0
    if scheme == "exact":
        decay = np.exp(-p.kappa * dt)
        sd = p.sigma * np.sqrt((1.0 - decay ** 2) / (2.0 * p.kappa))
        for k in range(n_steps):
            paths[:, k + 1] = p.theta * (1.0 - decay) + decay * paths[:, k] + sd * z[:, k]
    elif scheme == "euler":
        for k in range(n_steps):
            paths[:, k + 1] = paths[:, k] + p.kappa * (p.theta - paths[:, k]) * dt + p.sigma * np.sqrt(dt) * z[:, k]
    else:
        raise ValueError(f"unknown Vasicek scheme {scheme!r}")
    return times, paths


# ---------------------------------------------------------------------------
# CIR
# ---------------------------------------------------------------------------
def cir_mean(p: CIRParams, r0, t):
    return p.theta + (np.asarray(r0, dtype=float) - p.theta) * np.exp(-p.kappa * np.asarray(t, dtype=float))


def cir_variance(p: CIRParams, r0, t):
    t = np.asarray(t, dtype=float)
    e1, e2 = np.exp(-p.kappa * t), np.exp(-2.0 * p.kappa * t)
    return (np.asarray(r0, dtype=float) * p.sigma ** 2 / p.kappa * (e1 - e2)
            + p.theta * p.sigma ** 2 / (2.0 * p.kappa) * (1.0 - e1) ** 2)


def cir_B(p: CIRParams, tau, lambda_r: float = 0.0):
    """CIR bond sensitivity under the risk-neutral speed kappa_Q = kappa + sigma lambda_r."""
    tau = np.asarray(tau, dtype=float)
    kq = p.kappa + p.sigma * lambda_r
    h = np.sqrt(kq ** 2 + 2.0 * p.sigma ** 2)
    eh = np.expm1(h * tau)
    return 2.0 * eh / ((h + kq) * eh + 2.0 * h)


def cir_zcb_price(p: CIRParams, r, tau, lambda_r: float = 0.0):
    tau = np.asarray(tau, dtype=float)
    kq = p.kappa + p.sigma * lambda_r
    h = np.sqrt(kq ** 2 + 2.0 * p.sigma ** 2)
    eh = np.expm1(h * tau)
    denom = (h + kq) * eh + 2.0 * h
    log_A = (2.0 * p.kappa * p.theta / p.sigma ** 2) * (np.log(2.0 * h) + 0.5 * (kq + h) * tau - np.log(denom))
    return np.exp(log_A - cir_B(p, tau, lambda_r) * np.asarray(r, dtype=float))


def cir_yield(p: CIRParams, r, tau, lambda_r: float = 0.0):
    return -np.log(cir_zcb_price(p, r, tau, lambda_r)) / np.asarray(tau, dtype=float)


CIR_SCHEMES = ("exact", "euler", "full_truncation", "milstein")


def simulate_cir(p: CIRParams, r0: float, T: float, n_steps: int, n_paths: int,
                 scheme: str = "full_truncation", seed=None, normals: np.ndarray | None = None):
    r"""Simulate CIR paths.

    ``scheme``:
      * ``"exact"``           scaled non-central chi-square transition (Cox et al. 1985).
      * ``"euler"``           naive Euler-Maruyama. sqrt(r) of a negative rate gives NaN, and the
                              NaN is left in the path on purpose to show the discretisation failure.
      * ``"full_truncation"`` Lord, Koekkoek & van Dijk (2010) full-truncation Euler.
      * ``"milstein"``        reflected Milstein scheme |r + drift + diffusion + sigma^2 dt (Z^2-1)/4|.
    """
    times, dt = _grid(T, n_steps)
    rng = _rng(seed)
    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = r0
    if scheme == "exact":
        c = p.sigma ** 2 * (1.0 - np.exp(-p.kappa * dt)) / (4.0 * p.kappa)
        df = 4.0 * p.kappa * p.theta / p.sigma ** 2
        decay = np.exp(-p.kappa * dt)
        for k in range(n_steps):
            nonc = np.maximum(paths[:, k], 0.0) * decay / c
            paths[:, k + 1] = c * rng.noncentral_chisquare(df, nonc)
        return times, paths

    z = rng.standard_normal((n_paths, n_steps)) if normals is None else normals
    sq = np.sqrt(dt)
    for k in range(n_steps):
        r = paths[:, k]
        if scheme == "euler":
            with np.errstate(invalid="ignore"):
                paths[:, k + 1] = r + p.kappa * (p.theta - r) * dt + p.sigma * np.sqrt(r) * sq * z[:, k]
        elif scheme == "full_truncation":
            rp = np.maximum(r, 0.0)
            nxt = r + p.kappa * (p.theta - rp) * dt + p.sigma * np.sqrt(rp) * sq * z[:, k]
            paths[:, k + 1] = np.maximum(nxt, 0.0)
        elif scheme == "milstein":
            rp = np.maximum(r, 0.0)
            nxt = (r + p.kappa * (p.theta - r) * dt + p.sigma * np.sqrt(rp) * sq * z[:, k]
                   + 0.25 * p.sigma ** 2 * dt * (z[:, k] ** 2 - 1.0))
            paths[:, k + 1] = np.abs(nxt)
        else:
            raise ValueError(f"unknown CIR scheme {scheme!r}")
    return times, paths


def discretisation_failure_rate(paths: np.ndarray) -> dict:
    """Share of paths that go negative or NaN at any time step."""
    nan_paths = np.isnan(paths).any(axis=1)
    with np.errstate(invalid="ignore"):
        negative_paths = (np.nan_to_num(paths, nan=0.0) < 0.0).any(axis=1)
    return {"nan_fraction": float(nan_paths.mean()), "negative_fraction": float(negative_paths.mean()),
            "failure_fraction": float((nan_paths | negative_paths).mean())}


# ---------------------------------------------------------------------------
# CKLS
# ---------------------------------------------------------------------------
def simulate_ckls(p: CKLSParams, r0: float, T: float, n_steps: int, n_paths: int,
                  scheme: str = "full_truncation", seed=None, normals: np.ndarray | None = None):
    """CKLS paths with full-truncation Euler (default) or naive Euler."""
    times, dt = _grid(T, n_steps)
    z = _rng(seed).standard_normal((n_paths, n_steps)) if normals is None else normals
    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = r0
    sq = np.sqrt(dt)
    for k in range(n_steps):
        r = paths[:, k]
        if scheme == "full_truncation":
            rp = np.maximum(r, 0.0)
            paths[:, k + 1] = np.maximum(r + (p.alpha + p.beta * rp) * dt + p.sigma * rp ** p.gamma * sq * z[:, k], 0.0)
        elif scheme == "euler":
            with np.errstate(invalid="ignore"):
                paths[:, k + 1] = r + (p.alpha + p.beta * r) * dt + p.sigma * np.power(r, p.gamma) * sq * z[:, k]
        else:
            raise ValueError(f"unknown CKLS scheme {scheme!r}")
    return times, paths


# ---------------------------------------------------------------------------
# Hull-White
# ---------------------------------------------------------------------------
class ForwardCurveLike(Protocol):
    def discount(self, t): ...

    def forward(self, t): ...

    def forward_slope(self, t): ...


class HullWhiteModel:
    r"""Hull-White one-factor model fitted exactly to an initial forward curve.

    theta(t) = d f^M(0,t)/dt + a f^M(0,t) + sigma^2 / (2a) (1 - e^{-2at}).
    The short rate splits as r_t = x_t + alpha(t), where x is a zero-mean OU process and
    alpha(t) = f^M(0,t) + sigma^2 / (2 a^2) (1 - e^{-at})^2, so exact simulation is available.
    """

    def __init__(self, a: float, sigma: float, curve: ForwardCurveLike):
        self.a, self.sigma, self.curve = float(a), float(sigma), curve

    def theta(self, t):
        t = np.asarray(t, dtype=float)
        a, s = self.a, self.sigma
        return self.curve.forward_slope(t) + a * self.curve.forward(t) + s ** 2 / (2.0 * a) * (1.0 - np.exp(-2.0 * a * t))

    def alpha(self, t):
        t = np.asarray(t, dtype=float)
        return self.curve.forward(t) + self.sigma ** 2 / (2.0 * self.a ** 2) * (1.0 - np.exp(-self.a * t)) ** 2

    def B(self, t, T):
        return (1.0 - np.exp(-self.a * (np.asarray(T, dtype=float) - np.asarray(t, dtype=float)))) / self.a

    def zcb_price(self, t, T, r_t):
        """P(t,T) given r(t); reproduces the market discount curve at t = 0."""
        t, T = np.asarray(t, dtype=float), np.asarray(T, dtype=float)
        a, s = self.a, self.sigma
        B = self.B(t, T)
        log_ratio = np.log(self.curve.discount(T)) - np.log(self.curve.discount(t))
        log_A = log_ratio + B * self.curve.forward(t) - s ** 2 / (4.0 * a) * (1.0 - np.exp(-2.0 * a * t)) * B ** 2
        return np.exp(log_A - B * np.asarray(r_t, dtype=float))

    def simulate(self, T: float, n_steps: int, n_paths: int, scheme: str = "exact", seed=None):
        times, dt = _grid(T, n_steps)
        z = _rng(seed).standard_normal((n_paths, n_steps))
        paths = np.empty((n_paths, n_steps + 1))
        r0 = float(self.curve.forward(0.0))
        paths[:, 0] = r0
        if scheme == "exact":
            decay = np.exp(-self.a * dt)
            sd = self.sigma * np.sqrt((1.0 - decay ** 2) / (2.0 * self.a))
            x = np.zeros(n_paths)
            alpha = self.alpha(times)
            for k in range(n_steps):
                x = decay * x + sd * z[:, k]
                paths[:, k + 1] = x + alpha[k + 1]
        elif scheme == "euler":
            theta = self.theta(times)
            for k in range(n_steps):
                paths[:, k + 1] = (paths[:, k] + (theta[k] - self.a * paths[:, k]) * dt
                                   + self.sigma * np.sqrt(dt) * z[:, k])
        else:
            raise ValueError(f"unknown Hull-White scheme {scheme!r}")
        return times, paths


def path_discount_factors(times: np.ndarray, paths: np.ndarray) -> np.ndarray:
    """exp(-int_0^T r_s ds) per path (trapezoidal rule)."""
    dt = np.diff(times)
    integral = np.sum(0.5 * (paths[:, 1:] + paths[:, :-1]) * dt, axis=1)
    return np.exp(-integral)
