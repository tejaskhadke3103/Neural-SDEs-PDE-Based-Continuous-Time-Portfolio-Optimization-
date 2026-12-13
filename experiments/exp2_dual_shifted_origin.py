"""Experiment 2: dual-process neural networks with an Ito-shifted origin.

1. Reproduces Sugishita & Ohkubo (2023), Fig. 2: OU process (gamma = sigma = 1, t = 1, n = 4, N = 12).
2. Compares unshifted (origin r = 0) and shifted (origin theta) dual networks on calibrated Vasicek
   and CIR short rates against closed-form conditional moments, as a function of |r_0 - theta|.
3. CKLS with fractional elasticity gamma (no closed form, and no unshifted expansion because
   r^{2 gamma} is not analytic at 0): shifted dual network vs 10^5-path Monte Carlo vs a standard
   backpropagation network trained on Monte Carlo samples. Wall-clock time of every pipeline is recorded.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from common import PALETTE, INK_2, plt, save_figure, save_table, source_note, standard_calibration, timer

from src.data_loader import load_market_data
from src.dual_embedding import DualProcessODE, ShortRateDualModel, TaylorSigmoidNet
from src.sde_models.short_rates import (CKLSParams, cir_mean, cir_variance, simulate_ckls, vasicek_mean,
                                        vasicek_variance)

HORIZON = 1.0          # moment horizon t (years)
N_CUTOFF, N_HIDDEN = 12, 6
MC_PATHS, MC_STEPS = 100_000, 252
SEED = 42


# ---------------------------------------------------------------------------
def ou_reproduction() -> None:
    print("[1] Sugishita-Ohkubo OU reproduction")
    ode = DualProcessODE([0.0, -1.0], [1.0], N_CUTOFF)
    x = np.linspace(-10, 10, 401)
    exact = {1: x * np.exp(-1.0), 2: (x * np.exp(-1.0)) ** 2 + 0.5 * (1.0 - np.exp(-2.0))}
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    for ax, m in zip(axes, (1, 2)):
        net = TaylorSigmoidNet(n_hidden=4, N=N_CUTOFF).fit(ode.solve(m, 1.0), n_starts=20, seed=SEED)
        ax.plot(x, exact[m], color=PALETTE[0], ls="--", lw=1.6, label="Analytical")
        ax.plot(x, net(x), color=PALETTE[1], label="Dual-process NN")
        ax.set_xlabel(r"initial value $x_0$")
        ax.set_title(f"({'ab'[m - 1]}) moment of order {m}, $t = 1$")
        ax.legend(loc="upper left" if m == 1 else "upper center")
    axes[0].set_ylabel(r"$\mathbb{E}[x_t^m \mid x_0]$")
    fig.suptitle(r"OU process $dx = -x\,dt + dW$: 4 hidden sigmoids, Taylor cut-off $N = 12$", y=1.02, fontsize=10.5)
    save_figure(fig, "exp2_ou_reproduction")


# ---------------------------------------------------------------------------
def _fit_dual(model: ShortRateDualModel, m: int) -> tuple[TaylorSigmoidNet, float]:
    start = time.perf_counter()
    net = TaylorSigmoidNet(N_HIDDEN, N_CUTOFF).fit(model.coefficients(m, HORIZON), n_starts=30, seed=SEED)
    return net, time.perf_counter() - start


def affine_models(cal: dict) -> pd.DataFrame:
    print("[2] Shifted vs unshifted origin on calibrated Vasicek and CIR")
    rows = []
    vas, cir = cal["vasicek"].params, cal["cir"].params
    specs = {
        "Vasicek": (vas, lambda r: vasicek_mean(vas, r, HORIZON), lambda r: vasicek_variance(vas, HORIZON)),
        "CIR": (cir, lambda r: cir_mean(cir, r, HORIZON), lambda r: cir_variance(cir, r, HORIZON)),
    }
    fig_m, axes_m = plt.subplots(2, 2, figsize=(9.5, 6.4))
    fig_r, axes_r = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    for col, (name, (params, mean_fn, var_fn)) in enumerate(specs.items()):
        nets = {}
        for shifted in (True, False):
            model = ShortRateDualModel(params, N=N_CUTOFF, shifted=shifted)
            nets[shifted] = (model, *zip(*[_fit_dual(model, m) for m in (1, 2)]))
        model_s = nets[True][0]
        s, theta = model_s.scale, model_s.theta
        r0 = np.linspace(max(1e-4, theta - 3 * s), theta + 3 * s, 241)
        exact_m1 = mean_fn(r0)
        exact_m2 = exact_m1 ** 2 + var_fn(r0)
        for row, (exact, label) in enumerate(((exact_m1, r"$\mathbb{E}[r_t]$"), (exact_m2, r"$\mathbb{E}[r_t^2]$"))):
            ax = axes_m[row, col]
            ax.plot(r0 * 100, exact * (100 if row == 0 else 1e4), color=INK_2, ls="--", lw=1.4, label="Closed form")
            for k, shifted in enumerate((False, True)):
                model, (n1, n2), _ = nets[shifted]
                x0 = model.to_state(r0)
                m1, m2 = n1(x0), n2(x0)
                o, sc = model.origin, model.scale
                pred = o + sc * m1 if row == 0 else o ** 2 + 2 * o * sc * m1 + sc ** 2 * m2
                lab = "Shifted origin ($r_0=\\theta$)" if shifted else "Unshifted origin ($r_0=0$)"
                ax.plot(r0 * 100, pred * (100 if row == 0 else 1e4), color=PALETTE[1 if shifted else 0], label=lab)
            ax.axvline(theta * 100, color=INK_2, lw=0.8, ls=":")
            ax.set_title(f"{name}: {label}" + (" (%)" if row == 0 else r" ($\%^2$)"))
            if row == 1:
                ax.set_xlabel(r"initial short rate $r_0$ (%)")
            if col == 0 and row == 0:
                ax.legend(loc="upper left")

        # Radial error in state units, averaged over r_0 = theta +- d s.
        dists = np.linspace(0.0, 3.0, 61)
        for shifted in (True, False):
            model, (n1, n2), times = nets[shifted]
            for m, net in ((1, n1), (2, n2)):
                errs = []
                for d in dists:
                    pts = np.array([theta - d * s, theta + d * s])
                    pts = pts[pts > 0] if name == "CIR" else pts
                    x0 = model.to_state(pts)
                    errs.append(np.mean((net(x0) - model.state_moment(x0, m, HORIZON)) ** 2))
                errs = np.array(errs)
                style = "-" if m == 2 else (0, (4, 2))
                axes_r[col].semilogy(dists, np.maximum(errs, 1e-20), ls=style, lw=2.0 if m == 2 else 1.4,
                                     color=PALETTE[1 if shifted else 0],
                                     label=f"{'Shifted' if shifted else 'Unshifted'}, $m={m}$")
                near = dists <= 0.5
                rows.append({"model": name, "embedding": "shifted" if shifted else "unshifted", "moment": m,
                             "mse_near_theta": float(np.mean(errs[near])), "mse_within_3sd": float(np.mean(errs)),
                             "fit_seconds": float(times[m - 1]), "coefficient_cost": float(net.cost)})
        axes_r[col].set_title(f"{name} (scale $s_y$ = {s * 1e4:.0f} bp)")
        axes_r[col].set_xlabel(r"distance from equilibrium $|r_0-\theta| / s_y$")
    axes_r[0].set_ylabel("squared error of state moment")
    axes_r[0].legend(loc="lower right", ncol=2)
    fig_m.suptitle(f"Conditional moments at horizon t = {HORIZON:g}y: dual-process NN vs closed form", y=1.0)
    fig_m.tight_layout()
    save_figure(fig_m, "exp2_shifted_vs_unshifted_moments")
    fig_r.suptitle("Radial error: Taylor embedding is exact near its expansion origin", y=1.03)
    save_figure(fig_r, "exp2_radial_mse_affine")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
class SigmoidMLP(torch.nn.Module):
    def __init__(self, n_hidden: int):
        super().__init__()
        self.hidden = torch.nn.Linear(1, n_hidden)
        self.out = torch.nn.Linear(n_hidden, 1, bias=False)

    def forward(self, x):
        return self.out(torch.sigmoid(self.hidden(x)))


def train_backprop(x: np.ndarray, y: np.ndarray, epochs: int = 3000, lr: float = 0.02) -> SigmoidMLP:
    torch.manual_seed(SEED)
    net = SigmoidMLP(N_HIDDEN).double()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    xt, yt = torch.from_numpy(x[:, None]), torch.from_numpy(y[:, None])
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.mean((net(xt) - yt) ** 2)
        loss.backward()
        opt.step()
        sched.step()
    return net


def ckls_experiment(cal: dict) -> tuple[pd.DataFrame, dict]:
    print("[3] CKLS: shifted dual NN vs 1e5-path Monte Carlo vs backpropagation NN")
    p: CKLSParams = cal["ckls"].params
    timings = {}
    model = ShortRateDualModel(p, N=N_CUTOFF, shifted=True)
    s, theta = model.scale, model.theta
    print(f"    CKLS alpha={p.alpha:.5f} beta={p.beta:.4f} sigma={p.sigma:.4f} gamma={p.gamma:.3f}; s_y={s:.5f}")

    with timer("dual ODE + Taylor fit (m=1,2)", timings):
        nets = {m: TaylorSigmoidNet(N_HIDDEN, N_CUTOFF).fit(model.coefficients(m, HORIZON), n_starts=10, seed=SEED)
                for m in (1, 2)}
    # The un-fitted dual ODE polynomial at the same cutoff isolates the network-fit error. A higher cutoff is not a
    # usable reference: for non-integer 2 gamma the truncated generator couples upwards and, at N = 30, the m = 2
    # coefficients diverge over a one-year horizon. Errors are therefore measured against the Monte Carlo estimate.
    reference_ode = model

    r0_grid = np.linspace(max(2e-4, theta - 0.9 * theta), theta + 0.9 * theta, 19)  # binomial series radius |r - theta| < theta
    with timer(f"Monte Carlo reference ({len(r0_grid)} r0 x {MC_PATHS:,} paths)", timings):
        mc = []
        rng = np.random.default_rng(SEED)
        for r0 in r0_grid:
            _, paths = simulate_ckls(p, r0, HORIZON, MC_STEPS, MC_PATHS, seed=rng)
            y = (paths[:, -1] - theta) / s
            mc.append((y.mean(), (y ** 2).mean(), y.std() / np.sqrt(MC_PATHS), (y ** 2).std() / np.sqrt(MC_PATHS)))
        mc = np.array(mc)

    with timer(f"backprop data ({MC_PATHS:,} single-path samples)", timings):
        rng = np.random.default_rng(SEED + 1)
        r0_train = rng.uniform(r0_grid.min(), r0_grid.max(), MC_PATHS)
        z = rng.standard_normal((MC_PATHS, MC_STEPS))
        dt = HORIZON / MC_STEPS
        r = r0_train.copy()
        for k in range(MC_STEPS):
            rp = np.maximum(r, 0.0)
            r = np.maximum(r + (p.alpha + p.beta * rp) * dt + p.sigma * rp ** p.gamma * np.sqrt(dt) * z[:, k], 0.0)
        x_train, y_train = (r0_train - theta) / s, (r - theta) / s
    with timer("backprop training (m=1,2; 3000 Adam epochs)", timings):
        bp = {m: train_backprop(x_train, y_train ** m) for m in (1, 2)}

    x_grid = model.to_state(r0_grid)
    x_fine = np.linspace(x_grid.min(), x_grid.max(), 301)
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.5))
    for k, m in enumerate((1, 2)):
        ax = axes[k]
        ref_fine = reference_ode.state_moment(x_fine, m, HORIZON)
        ax.plot(x_fine, ref_fine, color=INK_2, ls="--", lw=1.4, label=f"Dual ODE polynomial, N = {N_CUTOFF}")
        ax.errorbar(x_grid, mc[:, m - 1], yerr=2 * mc[:, m + 1], fmt="o", ms=4, color=PALETTE[2],
                    label=r"Monte Carlo $10^5$ paths ($\pm 2$ s.e.)", zorder=3)
        with torch.no_grad():
            bp_fine = bp[m](torch.from_numpy(x_fine[:, None])).numpy().ravel()
        ax.plot(x_fine, bp_fine, color=PALETTE[0], label="Backprop NN (MC data)")
        ax.plot(x_fine, nets[m](x_fine), color=PALETTE[1], label="Shifted dual NN")
        ax.set_title(f"CKLS ($\\gamma$={p.gamma:.2f}) state moment $m={m}$")
        ax.set_xlabel(r"$y_0 = (r_0-\theta)/s_y$")
        if k == 0:
            ax.legend(loc="upper left")
        ref_grid = mc[:, m - 1]
        with torch.no_grad():
            bp_grid = bp[m](torch.from_numpy(x_grid[:, None])).numpy().ravel()
        near = np.abs(r0_grid - theta) <= 0.25 * theta
        for name, pred in (("shifted dual NN", nets[m](x_grid)), ("backprop NN", bp_grid),
                           (f"dual ODE polynomial N={N_CUTOFF}", reference_ode.state_moment(x_grid, m, HORIZON))):
            err = (pred - ref_grid) ** 2
            rows.append({"model": "CKLS", "embedding": name + " vs MC", "moment": m,
                         "mse_near_theta": float(err[near].mean()), "mse_within_3sd": float(err.mean()),
                         "mc_standard_error_sq": float(np.mean(mc[:, m + 1] ** 2))})
        dist = np.abs(x_fine)
        order = np.argsort(dist)
        axes[2].semilogy(dist[order], np.maximum((nets[m](x_fine) - ref_fine)[order] ** 2, 1e-20), color=PALETTE[1],
                         ls="-" if m == 2 else (0, (4, 2)), lw=2.0 if m == 2 else 1.4, label=f"Shifted dual, m={m}")
        axes[2].semilogy(dist[order], np.maximum((bp_fine - ref_fine)[order] ** 2, 1e-20), color=PALETTE[0],
                         ls="-" if m == 2 else (0, (4, 2)), lw=2.0 if m == 2 else 1.4, label=f"Backprop, m={m}")
    mc_err = np.mean((mc[:, :2] - np.column_stack([reference_ode.state_moment(x_grid, 1, HORIZON),
                                                   reference_ode.state_moment(x_grid, 2, HORIZON)])) / mc[:, 2:4], axis=0)
    print(f"    mean MC z-score vs dual ODE: m=1 {mc_err[0]:+.2f}, m=2 {mc_err[1]:+.2f}")
    axes[2].set_title("Squared error vs distance from $\\theta$")
    axes[2].set_xlabel(r"$|y_0|$")
    axes[2].legend(loc="lower right", ncol=2, fontsize=7.5)
    save_figure(fig, "exp2_ckls_dual_vs_backprop")
    return pd.DataFrame(rows), timings


def wallclock_plot(timings: dict) -> None:
    dual = timings["dual ODE + Taylor fit (m=1,2)"]
    bp = sum(v for k, v in timings.items() if k.startswith("backprop"))
    mc = next(v for k, v in timings.items() if k.startswith("Monte Carlo"))
    labels = ["Dual-process NN\n(ODE + least squares)", "Backprop NN\n(MC data + Adam)", "Monte Carlo grid\n(19 x 1e5 paths)"]
    values = [dual, bp, mc]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    bars = ax.barh(labels[::-1], values[::-1], color=[PALETTE[2], PALETTE[0], PALETTE[1]], height=0.55)
    for bar, v in zip(bars, values[::-1]):
        ax.text(bar.get_width() * 1.02, bar.get_y() + bar.get_height() / 2, f"{v:.2f}s  ({v / dual:.1f}x)",
                va="center", fontsize=8.5, color=INK_2)
    ax.set_xlabel("wall-clock seconds (CPU)")
    ax.set_xlim(0, max(values) * 1.35)
    ax.grid(axis="y", visible=False)
    ax.set_title("CKLS moment network: cost of each pipeline (relative to dual NN)")
    save_figure(fig, "exp2_wallclock")


def main() -> None:
    torch.set_num_threads(max(1, torch.get_num_threads()))
    market = load_market_data()
    print(f"exp2 | {source_note(market.source)}")
    cal = standard_calibration(market)
    ou_reproduction()
    affine = affine_models(cal)
    ckls, timings = ckls_experiment(cal)
    wallclock_plot(timings)
    table = pd.concat([affine, ckls], ignore_index=True)
    save_table(table, "exp2_metrics", index=False)
    save_table(pd.Series(timings, name="seconds").to_frame(), "exp2_wallclock")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3e}"))


if __name__ == "__main__":
    main()
