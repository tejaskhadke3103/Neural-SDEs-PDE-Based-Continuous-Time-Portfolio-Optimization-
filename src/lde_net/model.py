r"""LDE-Net: Levy-induced stochastic differential equation network (Yang, Gao, Lu, Duan & Liu 2023).

The hidden state evolves through K Euler-Maruyama layers that share parameters on [0, T]:
    X_{k+1} = X_k + f(X_k; theta_f) dt + g(x_0; theta_g) sigma_max dt^{1/alpha} L_k,   L_k ~ S_alpha(1, 0, 0),
with dt = T / K. alpha = 2 recovers the Gaussian SDE-Net of Kong, Sun & Zhang (2020).

* Drift net f: two spectrally normalised linear layers with tanh, so Lip(f) <= 1 uniformly in the width
  (Assumption 1 of Yang et al.).
* Diffusion net g: a two-layer MLP with sigmoid output that depends only on the input x_0. It is trained
  with binary cross-entropy to output about 0 on in-distribution inputs and about 1 on inputs perturbed
  out of distribution (x_0 + eps_OOD), so g measures epistemic uncertainty.
* Readout: horizon-specific learnable queries attend over the trajectory {X_0, ..., X_K} (a lightweight
  self-attention head), returning a Gaussian mean and variance for each forecast horizon. The drift
  part is trained with the Gaussian negative log-likelihood (the first term of Eq. 2.5).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn.utils import spectral_norm

from .levy_noise import cms_stable_torch


class DriftNet(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.net = nn.Sequential(spectral_norm(nn.Linear(hidden, hidden)), nn.Tanh(),
                                 spectral_norm(nn.Linear(hidden, hidden)))

    def forward(self, x):
        return self.net(x)


class DiffusionNet(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1), nn.Sigmoid())

    def forward(self, x0):
        return self.net(x0)


class AttentionReadout(nn.Module):
    """Horizon queries attend over the K+1 latent states of the SDE trajectory."""

    def __init__(self, hidden: int, horizon: int, attn_dim: int = 32):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(horizon, attn_dim) / np.sqrt(attn_dim))
        self.key = nn.Linear(hidden, attn_dim)
        self.value = nn.Linear(hidden, attn_dim)
        self.out_mean = nn.Linear(attn_dim, 1)
        self.out_logvar = nn.Linear(attn_dim, 1)
        self.scale = 1.0 / np.sqrt(attn_dim)

    def forward(self, trajectory):                        # trajectory: (batch, K+1, hidden)
        k, v = self.key(trajectory), self.value(trajectory)
        scores = torch.einsum("hd,bkd->bhk", self.queries, k) * self.scale
        weights = torch.softmax(scores, dim=-1)
        context = torch.einsum("bhk,bkd->bhd", weights, v)
        mean = self.out_mean(context).squeeze(-1)
        logvar = self.out_logvar(context).squeeze(-1).clamp(-12.0, 4.0)
        return mean, logvar, weights


@dataclass
class LDENetConfig:
    input_dim: int
    horizon: int = 4
    hidden: int = 64
    alpha: float = 1.5
    n_layers: int = 8
    T: float = 1.0
    sigma_max: float = 0.5
    clip_val: float = 10.0
    ood_noise: float = 2.0


class LDENet(nn.Module):
    def __init__(self, config: LDENetConfig):
        super().__init__()
        self.config = config
        c = config
        self.embed = nn.Linear(c.input_dim, c.hidden)
        self.drift = DriftNet(c.hidden)
        self.diffusion = DiffusionNet(c.input_dim)
        self.head = AttentionReadout(c.hidden, c.horizon)
        self.dt = c.T / c.n_layers

    @property
    def noise_scale(self) -> float:
        """dt^{1/alpha}: the self-similar Levy scaling (dt^{1/2} only when alpha = 2)."""
        return self.dt ** (1.0 / self.config.alpha)

    def forward(self, x0: torch.Tensor, stochastic: bool = True, detach_diffusion: bool = True,
                generator: torch.Generator | None = None):
        c = self.config
        state = self.embed(x0)
        g = self.diffusion(x0)
        if detach_diffusion:
            g = g.detach()
        traj = [state]
        for _ in range(c.n_layers):
            state = state + self.drift(state) * self.dt
            if stochastic:
                L = cms_stable_torch(c.alpha, state.shape, generator=generator, dtype=state.dtype, clip_val=c.clip_val)
                state = state + c.sigma_max * g * self.noise_scale * L
            traj.append(state)
        mean, logvar, attn = self.head(torch.stack(traj, dim=1))
        return mean, logvar, g, attn

    @torch.no_grad()
    def predict(self, x0: torch.Tensor, n_mc: int = 20, seed: int = 0):
        """Monte Carlo ensemble over Levy paths: predictive mean, total std, and the diffusion signal g(x0)."""
        gen = torch.Generator().manual_seed(seed)
        means, variances = [], []
        for _ in range(n_mc):
            m, lv, g, _ = self.forward(x0, stochastic=True, generator=gen)
            means.append(m)
            variances.append(lv.exp())
        means, variances = torch.stack(means), torch.stack(variances)
        total_var = variances.mean(0) + means.var(0, unbiased=False)
        return means.mean(0), total_var.sqrt(), g.squeeze(-1)

    @torch.no_grad()
    def uncertainty(self, x0: torch.Tensor) -> torch.Tensor:
        return self.diffusion(x0).squeeze(-1)


def gaussian_nll(mean, logvar, target):
    return 0.5 * torch.mean(logvar + (target - mean) ** 2 / logvar.exp())


def train_ldenet(model: LDENet, x_train: np.ndarray, y_train: np.ndarray, epochs: int = 60, batch_size: int = 128,
                 lr: float = 1e-3, lr_diffusion: float = 5e-4, seed: int = 42, verbose: bool = False) -> dict:
    """Alternating optimisation of Eq. (2.5).

    (i) The drift net, embedding and readout minimise the Gaussian NLL of the targets under Levy-driven
    forward passes. (ii) The diffusion net minimises BCE(g(x_0), 0) + BCE(g(x_0 + eps_OOD), 1).
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    X = torch.as_tensor(x_train, dtype=torch.float32)
    Y = torch.as_tensor(y_train, dtype=torch.float32)
    drift_params = [p for n, p in model.named_parameters() if not n.startswith("diffusion")]
    opt_f = torch.optim.Adam(drift_params, lr=lr)
    opt_g = torch.optim.Adam(model.diffusion.parameters(), lr=lr_diffusion)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, epochs)
    bce = nn.BCELoss()
    history = {"nll": [], "bce": []}
    n = len(X)
    for epoch in range(epochs):
        perm = torch.randperm(n, generator=gen)
        nll_sum, bce_sum = 0.0, 0.0
        model.train()
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb, yb = X[idx], Y[idx]
            mean, logvar, _, _ = model(xb, stochastic=True, generator=gen)
            loss = gaussian_nll(mean, logvar, yb)
            opt_f.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(drift_params, 5.0)
            opt_f.step()

            x_ood = xb + model.config.ood_noise * xb.std() * torch.randn(xb.shape, generator=gen)
            g_in, g_out = model.diffusion(xb), model.diffusion(x_ood)
            loss_g = bce(g_in, torch.zeros_like(g_in)) + bce(g_out, torch.ones_like(g_out))
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()
            nll_sum += float(loss) * len(idx)
            bce_sum += float(loss_g) * len(idx)
        sched.step()
        history["nll"].append(nll_sum / n)
        history["bce"].append(bce_sum / n)
        if verbose and (epoch + 1) % 10 == 0:
            print(f"    epoch {epoch + 1:3d}  NLL {history['nll'][-1]:+.4f}  BCE {history['bce'][-1]:.4f}")
    model.eval()
    return history


class LSTMForecaster(nn.Module):
    """LSTM baseline (Hochreiter & Schmidhuber 1997) on the same delay windows."""

    def __init__(self, horizon: int, hidden: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, batch_first=True)
        self.out = nn.Linear(hidden, horizon)

    def forward(self, x):
        h, _ = self.lstm(x.unsqueeze(-1))
        return self.out(h[:, -1])


def train_lstm(model: LSTMForecaster, x_train, y_train, epochs: int = 60, batch_size: int = 128, lr: float = 2e-3,
               seed: int = 42) -> list:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    X = torch.as_tensor(x_train, dtype=torch.float32)
    Y = torch.as_tensor(y_train, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=gen)
        total = 0.0
        for start in range(0, len(X), batch_size):
            idx = perm[start:start + batch_size]
            loss = torch.mean((model(X[idx]) - Y[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        losses.append(total / len(X))
    model.eval()
    return losses


def fit_ar_differences(series: np.ndarray, max_lag: int = 10) -> tuple[np.ndarray, int]:
    """ARIMA(p,1,0) by OLS on first differences; p chosen by AIC. Returns (coefficients incl. intercept, p)."""
    d = np.diff(np.asarray(series, dtype=float))
    best = None
    for p in range(1, max_lag + 1):
        Y = d[p:]
        X = np.column_stack([np.ones(len(Y))] + [d[p - k: len(d) - k] for k in range(1, p + 1)])
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        resid = Y - X @ coef
        aic = len(Y) * np.log(resid @ resid / len(Y)) + 2 * (p + 1)
        if best is None or aic < best[0]:
            best = (aic, coef, p)
    return best[1], best[2]


def forecast_ar_differences(history: np.ndarray, coef: np.ndarray, p: int, horizon: int) -> np.ndarray:
    """Recursive multi-step ARIMA(p,1,0) forecast of levels from the end of ``history``."""
    levels = list(np.asarray(history, dtype=float))
    diffs = list(np.diff(levels)[-p:])
    out = []
    for _ in range(horizon):
        nxt = coef[0] + sum(coef[k] * diffs[-k] for k in range(1, p + 1))
        diffs.append(nxt)
        levels.append(levels[-1] + nxt)
        out.append(levels[-1])
    return np.array(out)
