r"""Symmetric alpha-stable noise via the Chambers-Mallows-Stuck (1976) method.

For U ~ Uniform(-pi/2, pi/2) and W ~ Exp(1), independent,
    L = sin(alpha U) / (cos U)^{1/alpha} * (cos((1 - alpha) U) / W)^{(1 - alpha) / alpha}
is a standard symmetric alpha-stable variable S_alpha(1, 0, 0) with characteristic function
exp(-|u|^alpha). At alpha = 2 this law is N(0, 2). The ``gaussian_at_two`` switch returns the
SDE-Net convention N(0, 1) instead.

Self-similarity: an alpha-stable Levy motion has increments L_{t+dt} - L_t ~ dt^{1/alpha} S_alpha(1, 0, 0),
so the Euler scheme must scale noise by dt^{1/alpha}, not the Brownian dt^{1/2}.
"""
from __future__ import annotations

import numpy as np


def cms_stable(alpha: float, size, rng: np.random.Generator | None = None, gaussian_at_two: bool = False) -> np.ndarray:
    """NumPy draws of S_alpha(1, 0, 0), alpha in (0, 2]."""
    if not 0.0 < alpha <= 2.0:
        raise ValueError("alpha must lie in (0, 2]")
    rng = np.random.default_rng() if rng is None else rng
    if alpha == 2.0:
        z = rng.standard_normal(size)
        return z if gaussian_at_two else np.sqrt(2.0) * z
    u = rng.uniform(-np.pi / 2.0, np.pi / 2.0, size)
    w = rng.exponential(1.0, size)
    if alpha == 1.0:
        return np.tan(u)
    return (np.sin(alpha * u) / np.cos(u) ** (1.0 / alpha)) * (np.cos((1.0 - alpha) * u) / w) ** ((1.0 - alpha) / alpha)


def cms_stable_torch(alpha: float, shape, generator=None, dtype=None,
                     clip_val: float | None = 10.0, gaussian_at_two: bool = True) -> torch.Tensor:
    """Torch draws of S_alpha(1, 0, 0) with optional symmetric amplitude clipping.

    Clipping at ``clip_val`` (default 10) keeps SGD gradients finite under infinite-variance noise while
    keeping jumps an order of magnitude larger than a Gaussian shock. At alpha = 2 the Gaussian SDE-Net
    baseline uses N(0, 1).
    """
    import torch

    dtype = torch.float32 if dtype is None else dtype
    if alpha == 2.0:
        z = torch.randn(shape, generator=generator, dtype=dtype)
        out = z if gaussian_at_two else np.sqrt(2.0) * z
    else:
        u = (torch.rand(shape, generator=generator, dtype=dtype) - 0.5) * np.pi
        w = -torch.log(torch.rand(shape, generator=generator, dtype=dtype).clamp_min(1e-12))
        a = float(alpha)
        out = (torch.sin(a * u) / torch.cos(u).clamp_min(1e-12) ** (1.0 / a)) * \
              (torch.cos((1.0 - a) * u) / w) ** ((1.0 - a) / a)
    if clip_val is not None:
        out = out.clamp(-clip_val, clip_val)
    return out


def stable_increments(alpha: float, dt: float, size, rng: np.random.Generator | None = None) -> np.ndarray:
    """Levy-motion increments dL ~ dt^{1/alpha} S_alpha(1, 0, 0)."""
    return dt ** (1.0 / alpha) * cms_stable(alpha, size, rng)


def empirical_characteristic_function(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Real part of E[exp(i u X)] (the imaginary part vanishes for symmetric laws)."""
    return np.mean(np.cos(np.outer(u, x)), axis=1)
