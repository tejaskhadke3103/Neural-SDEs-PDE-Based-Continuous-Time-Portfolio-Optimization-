r"""Physics-informed neural network for the portfolio HJB equation (Raissi, Perdikaris & Karniadakis 2019).

Ansatz psi_theta(t, z, p) = (T - t) N_theta(t_hat, z_hat, p_hat), so psi(T) = 0 holds exactly and
g_theta = exp(gamma psi_theta) = exp((T - t) gamma N_theta) is the spec's g = exp((T - t) MLP) with the
output scaled by gamma (this keeps the Kelly case gamma = 0 regular). N is a 3 x 64 tanh MLP in float64.

Residual for a state z in R^d driven by dz = mu(z) dt + Sigma_Z(z) dW (W in R^m) and assets with excess
returns eta and volatility Sigma (2 x m):
    R = psi_t + mu'grad psi + 1/2 tr(Sigma_Z Sigma_Z' Hess psi) + gamma/2 |Sigma_Z' grad psi|^2 + r(z)
        + max_{pi in K} { pi'b - 1/2 pi'Q pi },   b = eta + gamma Sigma Sigma_Z' grad psi,  Q = (1-gamma) Sigma Sigma'.
The maximiser is computed exactly (box QP) under no_grad: by the envelope theorem the derivative of the
max with respect to b is pi*, so treating pi* as fixed gives the correct gradient of the loss.

Extra network inputs p (a "parametric" PINN): the leverage cap c (box [0, c]^2) and the equity premium
eta_S, so a single network serves every pi_max(t) = pibar (1 - 0.5 g_LDE(X_t)) and every forecast drift.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from scipy.linalg import expm
from scipy.integrate import cumulative_trapezoid
from torch import nn

from .market import ThreeAssetMarket, solve_box_qp

DTYPE = torch.float64


class PsiNet(nn.Module):
    def __init__(self, d_in: int, hidden: int = 64, layers: int = 3, activation: str = "tanh"):
        super().__init__()
        acts = {"tanh": nn.Tanh, "relu": nn.ReLU}
        if activation not in acts:
            raise ValueError("activation must be 'tanh' or 'relu'")
        mods, d = [], d_in
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), acts[activation]()]
            d = hidden
        mods.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*mods).to(DTYPE)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _uniform(n, lo, hi, gen):
    lo, hi = torch.as_tensor(lo, dtype=DTYPE), torch.as_tensor(hi, dtype=DTYPE)
    return lo + (hi - lo) * torch.rand((n,) + lo.shape, generator=gen, dtype=DTYPE)


class ShortRateHJB:
    """One-factor problem: state r; optional parameter inputs cap c (box [0, c]^2) and eta_S."""

    state_dim = 1

    def __init__(self, market: ThreeAssetMarket, gamma: float, T: float, r_range, box=(-np.inf, np.inf),
                 cap_range=None, eta_s_range=None):
        self.market, self.gamma, self.T = market, float(gamma), float(T)
        self.z_lo, self.z_hi = np.array([r_range[0]], float), np.array([r_range[1]], float)
        self.box = box
        self.param_names, lo, hi = [], [], []
        for name, rng in (("cap", cap_range), ("eta_s", eta_s_range)):
            if rng is not None:
                self.param_names.append(name)
                lo.append(rng[0])
                hi.append(rng[1])
        self.p_lo, self.p_hi = np.array(lo, float), np.array(hi, float)

    @property
    def n_params(self) -> int:
        return len(self.param_names)

    def describe(self) -> dict:
        m = self.market
        return {"kind": "short_rate", "model": m.model, "params": repr(m.params), "lambda_r": m.lambda_r,
                "eta_s": m.eta_s, "sigma_s": m.sigma_s, "rho": m.rho, "tau_b": m.tau_b, "B_bond": m.B_bond,
                "gamma": self.gamma,
                "T": self.T, "z": [self.z_lo.tolist(), self.z_hi.tolist()], "box": [float(b) for b in self.box],
                "p": [self.param_names, self.p_lo.tolist(), self.p_hi.tolist()]}

    def sample_state(self, n, gen):
        """Uniform in r, except that for CKLS/CIR on [0, r_max] half the points follow r = r_max u^2: the
        diffusion sigma r^gamma has an infinite slope at r = 0 and psi has a boundary layer there."""
        z = _uniform(n, self.z_lo, self.z_hi, gen)
        if self.market.model != "vasicek" and self.z_lo[0] == 0.0:
            half = n // 2
            z[:half, 0] = self.z_hi[0] * torch.rand(half, generator=gen, dtype=DTYPE) ** 2
        return z

    def _param(self, p, name):
        return p[:, self.param_names.index(name)] if name in self.param_names else None

    def coefficients(self, z, p):
        m, r = self.market, z[:, 0]
        eta_s = self._param(p, "eta_s")
        eta, S = m.eta(r, eta_s), m.Sigma(r)
        sig_z = torch.stack([m.sigma_r(r), 0.0 * r], -1)[:, None, :]          # (n, 1, 2)
        cap = self._param(p, "cap")
        if cap is not None:
            lo, hi = torch.zeros_like(eta), cap[:, None].expand_as(eta)
        else:
            lo, hi = self.box
        return m.drift(r)[:, None], sig_z, r, eta, S, lo, hi


class DNSHJB:
    r"""Three-factor Dynamic Nelson-Siegel state Z = (L, S, C) with constant asset premia and volatilities.

    dZ = K (mu - Z) dt + Sigma_Z dW_Z, r = phi_r'Z, rolling tau_B-year zero with loading -tau_B phi_b'Sigma_Z,
    equity loading sigma_S [rho_Z', sqrt(1 - |rho_Z|^2)] on the shocks (W_Z, W_perp).
    """

    n_params = 0
    param_names: list = []

    def __init__(self, K, mu, chol, phi_r, phi_b, tau_b, eta, sigma_s, rho_z, gamma, T, z_lo, z_hi,
                 box=(-np.inf, np.inf)):
        self.K, self.mu, self.chol = (np.asarray(v, float) for v in (K, mu, chol))
        self.phi_r, self.phi_b, self.rho_z = (np.asarray(v, float) for v in (phi_r, phi_b, rho_z))
        self.tau_b, self.eta, self.sigma_s = float(tau_b), np.asarray(eta, float), float(sigma_s)
        self.gamma, self.T, self.box = float(gamma), float(T), box
        self.z_lo, self.z_hi = np.asarray(z_lo, float), np.asarray(z_hi, float)
        self.state_dim = 3
        self.p_lo = self.p_hi = np.zeros(0)
        sig_z = np.hstack([self.chol, np.zeros((3, 1))])                        # (3, 4)
        bond = np.append(-self.tau_b * self.phi_b @ self.chol, 0.0)
        equity = self.sigma_s * np.append(self.rho_z, np.sqrt(1.0 - self.rho_z @ self.rho_z))
        self.sig_z, self.S = sig_z, np.vstack([bond, equity])                  # (3, 4), (2, 4)

    def describe(self) -> dict:
        d = {k: np.asarray(getattr(self, k)).round(12).tolist() for k in
             ("K", "mu", "chol", "phi_r", "phi_b", "eta", "rho_z", "z_lo", "z_hi")}
        d.update(kind="dns", tau_b=self.tau_b, sigma_s=self.sigma_s, gamma=self.gamma, T=self.T,
                 box=[float(b) for b in self.box])
        return d

    def coefficients(self, z, p):
        n = z.shape[0]
        K, mu = torch.as_tensor(self.K, dtype=DTYPE), torch.as_tensor(self.mu, dtype=DTYPE)
        drift = (mu - z) @ K.T
        sig_z = torch.as_tensor(self.sig_z, dtype=DTYPE).expand(n, 3, 4)
        rate = z @ torch.as_tensor(self.phi_r, dtype=DTYPE)
        eta = torch.as_tensor(self.eta, dtype=DTYPE).expand(n, 2)
        S = torch.as_tensor(self.S, dtype=DTYPE).expand(n, 2, 4)
        return drift, sig_z, rate, eta, S, self.box[0], self.box[1]

    def affine_solution(self, n_tau: int = 2001):
        r"""Semi-closed form psi = A(tau) + D(tau)'Z (exact also under box constraints, since eta, Sigma are constant).

        D(tau) = (I - e^{-K'tau}) (K')^{-1} phi_r and dA/dtau = (K mu)'D + gamma/2 |Sigma_Z'D|^2 + H_K(D).
        """
        tau = np.linspace(0.0, self.T, n_tau)
        Kt_inv_phi = np.linalg.solve(self.K.T, self.phi_r)
        D = np.stack([(np.eye(3) - expm(-self.K.T * s)) @ Kt_inv_phi for s in tau])
        v = D @ self.sig_z                                                      # (n_tau, 4)
        Q = (1.0 - self.gamma) * self.S @ self.S.T
        b = self.eta[None, :] + self.gamma * v @ self.S.T
        pis, H = solve_box_qp(b, np.broadcast_to(Q, (n_tau, 2, 2)), self.box[0], self.box[1])
        dA = D @ (self.K @ self.mu) + 0.5 * self.gamma * np.sum(v ** 2, -1) + H
        A = cumulative_trapezoid(dA, tau, initial=0.0)

        def psi(t, z):
            tt = self.T - np.asarray(t, dtype=float)
            Dz = np.stack([np.interp(tt, tau, D[:, i]) for i in range(3)], -1)
            return np.interp(tt, tau, A) + np.sum(Dz * np.asarray(z, dtype=float), -1)

        return psi


@dataclass
class PINNConfig:
    hidden: int = 64
    layers: int = 3
    activation: str = "tanh"
    adam_steps: int = 3000
    lr: float = 2e-3
    batch: int = 1024
    lbfgs_iters: int = 500
    lbfgs_points: int = 4096
    seed: int = 42


class HJBPINN:
    def __init__(self, problem, config: PINNConfig | None = None):
        self.problem = problem
        self.config = config or PINNConfig()
        c = self.config
        torch.manual_seed(c.seed)
        self.net = PsiNet(1 + problem.state_dim + problem.n_params, c.hidden, c.layers, c.activation)
        self.history: dict = {"adam": [], "lbfgs": []}

    def describe(self) -> dict:
        return {"problem": self.problem.describe(), "config": asdict(self.config)}

    # ------------------------------------------------------------------ evaluation
    def _normalise(self, t, z, p):
        pr = self.problem
        parts = [2.0 * t[:, None] / pr.T - 1.0,
                 2.0 * (z - torch.as_tensor(pr.z_lo)) / torch.as_tensor(pr.z_hi - pr.z_lo) - 1.0]
        if pr.n_params:
            parts.append(2.0 * (p - torch.as_tensor(pr.p_lo)) / torch.as_tensor(pr.p_hi - pr.p_lo) - 1.0)
        return torch.cat(parts, -1)

    def psi_tensor(self, t, z, p=None):
        return (self.problem.T - t) * self.net(self._normalise(t, z, p))

    def _derivatives(self, t, z, p, hessian: bool = True):
        t = t.detach().requires_grad_(True)
        z = z.detach().requires_grad_(True)
        psi = self.psi_tensor(t, z, p)
        psi_t, grad = torch.autograd.grad(psi.sum(), (t, z), create_graph=True)
        hess = None
        if hessian:
            hess = torch.stack([torch.autograd.grad(grad[:, i].sum(), z, create_graph=True)[0]
                                for i in range(z.shape[1])], 1)
        return psi, psi_t, grad, hess

    def _hamiltonian_inputs(self, z, p, grad):
        drift, sig_z, rate, eta, S, lo, hi = self.problem.coefficients(z.detach(), p)
        gam = self.problem.gamma
        v = torch.einsum("ndm,nd->nm", sig_z, grad)
        b = eta + gam * torch.einsum("nam,nm->na", S, v)
        Q = (1.0 - gam) * S @ S.transpose(-1, -2)
        return drift, sig_z, rate, eta, S, lo, hi, v, b, Q

    def residual(self, t, z, p=None):
        psi, psi_t, grad, hess = self._derivatives(t, z, p)
        drift, sig_z, rate, eta, S, lo, hi, v, b, Q = self._hamiltonian_inputs(z, p, grad)
        with torch.no_grad():
            pi, _ = solve_box_qp(b.detach(), Q, lo, hi)
        H = (pi * b).sum(-1) - 0.5 * torch.einsum("na,nab,nb->n", pi, Q, pi)
        diffusion = 0.5 * torch.einsum("ndm,nem,nde->n", sig_z, sig_z, hess)
        return (psi_t + (drift * grad).sum(-1) + diffusion + 0.5 * self.problem.gamma * (v ** 2).sum(-1)
                + rate + H)

    def _sample(self, n, gen):
        pr = self.problem
        t = _uniform(n, 0.0, pr.T, gen)
        z = pr.sample_state(n, gen) if hasattr(pr, "sample_state") else _uniform(n, pr.z_lo, pr.z_hi, gen)
        p = _uniform(n, pr.p_lo, pr.p_hi, gen) if pr.n_params else None
        return t, z, p

    # ------------------------------------------------------------------ training
    def train(self, verbose: bool = False) -> dict:
        c = self.config
        gen = torch.Generator().manual_seed(c.seed)
        opt = torch.optim.Adam(self.net.parameters(), lr=c.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(c.adam_steps, 1), eta_min=c.lr * 1e-2)
        for step in range(c.adam_steps):
            loss = torch.mean(self.residual(*self._sample(c.batch, gen)) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if step % 50 == 0 or step == c.adam_steps - 1:
                self.history["adam"].append((step, float(loss)))
                if verbose and step % 500 == 0:
                    print(f"    adam {step:5d}  loss {float(loss):.3e}")
        if c.lbfgs_iters > 0:
            pts = self._sample(c.lbfgs_points, gen)
            lbfgs = torch.optim.LBFGS(self.net.parameters(), lr=1.0, max_iter=c.lbfgs_iters,
                                      max_eval=int(1.25 * c.lbfgs_iters), history_size=50, tolerance_grad=1e-14,
                                      tolerance_change=1e-18, line_search_fn="strong_wolfe")

            def closure():
                lbfgs.zero_grad()
                loss = torch.mean(self.residual(*pts) ** 2)
                loss.backward()
                self.history["lbfgs"].append(float(loss))
                return loss

            lbfgs.step(closure)
        val = self._sample(c.lbfgs_points, torch.Generator().manual_seed(c.seed + 1))
        self.validation_loss = float(torch.mean(self.residual(*val).detach() ** 2))
        if verbose:
            print(f"    final loss {self.history['lbfgs'][-1] if self.history['lbfgs'] else loss:.3e}"
                  f"  validation {self.validation_loss:.3e}")
        return self.history

    def save(self, path) -> None:
        torch.save({"state": self.net.state_dict(), "history": self.history,
                    "validation_loss": getattr(self, "validation_loss", np.nan)}, path)

    def load(self, path) -> "HJBPINN":
        blob = torch.load(path, weights_only=False)
        self.net.load_state_dict(blob["state"])
        self.history, self.validation_loss = blob["history"], blob["validation_loss"]
        return self

    # ------------------------------------------------------------------ numpy interface
    def _inputs(self, t, z, p):
        pr = self.problem
        z = np.asarray(z, dtype=float)
        if pr.state_dim == 1 and (z.ndim == 0 or z.shape[-1] != 1):
            z = z[..., None]
        t = np.asarray(t, dtype=float)
        shape = np.broadcast_shapes(t.shape, z.shape[:-1])
        tt = torch.as_tensor(np.array(np.broadcast_to(t, shape)).ravel(), dtype=DTYPE)
        zz = torch.as_tensor(np.array(np.broadcast_to(z, shape + z.shape[-1:])).reshape(-1, pr.state_dim), dtype=DTYPE)
        pp = None
        if pr.n_params:
            p = np.array(np.broadcast_to(np.asarray(p, dtype=float), shape + (pr.n_params,)))
            pp = torch.as_tensor(p.reshape(-1, pr.n_params), dtype=DTYPE)
        return tt, zz, pp, shape

    def psi(self, t, z, p=None) -> np.ndarray:
        tt, zz, pp, shape = self._inputs(t, z, p)
        with torch.no_grad():
            return self.psi_tensor(tt, zz, pp).numpy().reshape(shape)

    def g(self, t, z, p=None) -> np.ndarray:
        return np.exp(self.problem.gamma * self.psi(t, z, p))

    def grad(self, t, z, p=None) -> np.ndarray:
        tt, zz, pp, shape = self._inputs(t, z, p)
        _, _, grad, _ = self._derivatives(tt, zz, pp, hessian=False)
        return grad.detach().numpy().reshape(shape + (self.problem.state_dim,))

    def second_derivative(self, t, z, p=None) -> np.ndarray:
        """Diagonal of the Hessian of psi (d^2 log g / dz^2 = gamma times this)."""
        tt, zz, pp, shape = self._inputs(t, z, p)
        _, _, _, hess = self._derivatives(tt, zz, pp)
        return torch.diagonal(hess, dim1=1, dim2=2).detach().numpy().reshape(shape + (self.problem.state_dim,))

    def residual_numpy(self, t, z, p=None) -> np.ndarray:
        tt, zz, pp, shape = self._inputs(t, z, p)
        return self.residual(tt, zz, pp).detach().numpy().reshape(shape)

    def policy(self, t, z, p=None) -> dict:
        """Optimal weights with the myopic / hedging split (hedge = total - myopic)."""
        tt, zz, pp, shape = self._inputs(t, z, p)
        _, _, grad, _ = self._derivatives(tt, zz, pp, hessian=False)
        _, _, _, eta, _, lo, hi, _, b, Q = self._hamiltonian_inputs(zz, pp, grad.detach())
        with torch.no_grad():
            total, _ = solve_box_qp(b, Q, lo, hi)
            myopic, _ = solve_box_qp(eta, Q, lo, hi)
        out = {"total": total.numpy().reshape(shape + (2,)), "myopic": myopic.numpy().reshape(shape + (2,))}
        out["hedge"] = out["total"] - out["myopic"]
        return out
