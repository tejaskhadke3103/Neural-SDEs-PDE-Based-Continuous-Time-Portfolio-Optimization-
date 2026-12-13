r"""Phase-space reconstruction diagnostics for a scalar time series.

* Cao (1997) false-nearest-neighbour statistics E1(m), E2(m) for the minimum embedding dimension.
* Wolf et al. (1985) orbit-tracking estimate of the maximum Lyapunov exponent, with the Lyapunov
  time h = 1 / lambda_max used as a safe prediction horizon.

Delay vectors use a delay tau (default 1): X_m(i) = (x_i, x_{i+tau}, ..., x_{i+(m-1)tau}).
Distances are maximum norms (as in Cao's paper) for E1/E2 and Euclidean for Wolf's method.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


def delay_embed(x: np.ndarray, m: int, tau: int = 1) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    n = len(x) - (m - 1) * tau
    if n <= 0:
        raise ValueError("series too short for this embedding")
    return np.column_stack([x[i * tau: i * tau + n] for i in range(m)])


@dataclass
class CaoResult:
    dims: np.ndarray
    E: np.ndarray
    E_star: np.ndarray
    E1: np.ndarray
    E2: np.ndarray
    m_star: int


def cao_embedding(x: np.ndarray, max_dim: int = 35, tau: int = 1, saturation_tol: float = 0.05) -> CaoResult:
    r"""Cao's E1(m) = E(m+1)/E(m) and E2(m) = E*(m+1)/E*(m) for m = 1..max_dim.

    a(i, m) = ||X_{m+1}(i) - X_{m+1}(n(i,m))|| / ||X_m(i) - X_m(n(i,m))||, with n(i, m) the nearest
    neighbour of X_m(i) in dimension m (ties at zero distance are skipped by taking the next neighbour).
    E(m) averages a(i, m); E*(m) averages |x_{i+m tau} - x_{n(i,m)+m tau}|.
    The embedding dimension m* is the first m + 1 at which E1 stops changing by more than
    ``saturation_tol`` (relative).
    """
    x = np.asarray(x, dtype=float)
    E, E_star = [], []
    for m in range(1, max_dim + 2):
        Y = delay_embed(x, m + 1, tau)            # the (m+1)-dim vectors define the usable range
        Xm = delay_embed(x, m, tau)[: len(Y)]
        tree = cKDTree(Xm)
        dist, idx = tree.query(Xm, k=3, p=np.inf)
        # skip self (column 0); use next neighbour if the nearest one coincides
        nn_d, nn_i = dist[:, 1], idx[:, 1]
        dup = nn_d <= 0.0
        nn_d = np.where(dup, dist[:, 2], nn_d)
        nn_i = np.where(dup, idx[:, 2], nn_i)
        valid = nn_d > 0.0
        num = np.max(np.abs(Y[valid] - Y[nn_i[valid]]), axis=1)
        E.append(np.mean(num / nn_d[valid]))
        E_star.append(np.mean(np.abs(Y[valid, -1] - Y[nn_i[valid], -1])))
    E, E_star = np.array(E), np.array(E_star)
    E1 = E[1:] / E[:-1]
    E2 = E_star[1:] / E_star[:-1]
    dims = np.arange(1, max_dim + 1)
    m_star = int(dims[-1])
    for k in range(1, len(E1)):
        if abs(E1[k] - E1[k - 1]) / max(abs(E1[k - 1]), 1e-12) < saturation_tol and E1[k] > 0.9:
            m_star = int(dims[k - 1] + 1)
            break
    return CaoResult(dims, E[:-1], E_star[:-1], E1, E2, m_star)


@dataclass
class WolfResult:
    lyapunov: float
    horizon: float
    running_estimate: np.ndarray
    n_replacements: int


def wolf_lyapunov(x: np.ndarray, m: int, tau: int = 1, evolve: int = 5, min_separation: int | None = None,
                  max_angle: float = 0.3 * np.pi, scale_min: float | None = None,
                  scale_max: float | None = None, dt: float = 1.0) -> WolfResult:
    r"""Wolf et al. (1985) fixed-evolution-time orbit-tracking algorithm.

    Starting from the nearest temporally separated neighbour of the first reference point, the pair is
    evolved for ``evolve`` steps. The log growth ln(L'_k / L_{k-1}) is accumulated, and a replacement
    neighbour is chosen that is close to the reference point and keeps the orientation of the
    separation vector (angle < ``max_angle``). Then
        lambda = (1 / (t_M - t_0)) sum_k ln(L'_k / L_{k-1}),  h = 1 / lambda.
    """
    Y = delay_embed(x, m, tau)
    n = len(Y)
    if min_separation is None:
        min_separation = m * tau + evolve
    d_all = np.linalg.norm(Y - Y.mean(axis=0), axis=1)
    spread = np.std(d_all) if np.std(d_all) > 0 else 1.0
    scale_min = 1e-3 * spread if scale_min is None else scale_min
    scale_max = 0.5 * spread if scale_max is None else scale_max
    tree = cKDTree(Y[:-evolve])

    def nearest(i, direction=None, exclude_window=min_separation):
        k = min(60, n - evolve - 1)
        dist, idx = tree.query(Y[i], k=k)
        best, best_score = None, np.inf
        for d, j in zip(dist, idx):
            if abs(j - i) <= exclude_window or d <= scale_min or j + evolve >= n:
                continue
            if d > scale_max and best is not None:
                break
            score = d
            if direction is not None:
                v = Y[j] - Y[i]
                cos = np.dot(v, direction) / (np.linalg.norm(v) * np.linalg.norm(direction) + 1e-300)
                angle = np.arccos(np.clip(abs(cos), -1.0, 1.0))
                if angle > max_angle:
                    continue
                score = d * (1.0 + angle)
            if score < best_score:
                best, best_score = j, score
        if best is None:  # fall back to the plain nearest admissible point
            for d, j in zip(dist, idx):
                if abs(j - i) > exclude_window and d > scale_min and j + evolve < n:
                    return int(j)
            return None
        return int(best)

    i, j = 0, nearest(0)
    total, steps, running, replacements = 0.0, 0, [], 0
    while j is not None and i + evolve < n and j + evolve < n:
        d0 = np.linalg.norm(Y[j] - Y[i])
        d1 = np.linalg.norm(Y[j + evolve] - Y[i + evolve])
        if d0 > 0 and d1 > 0:
            total += np.log(d1 / d0)
            steps += evolve
            running.append(total / (steps * dt))
        i += evolve
        if i + evolve >= n:
            break
        direction = Y[j + evolve] - Y[i] if j + evolve < n else None
        j_new = nearest(i, direction)
        replacements += 1
        j = j_new
    lam = total / (steps * dt) if steps else float("nan")
    horizon = 1.0 / lam if lam > 0 else float("inf")
    return WolfResult(float(lam), float(horizon), np.array(running), replacements)


def normalize_series(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return (x - x.min()) / (x.max() - x.min())
