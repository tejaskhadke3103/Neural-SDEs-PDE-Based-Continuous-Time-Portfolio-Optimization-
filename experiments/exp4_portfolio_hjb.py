"""Experiment 4: HJB verification, myopic vs hedging decomposition and the out-of-sample backtest.

Part A  white-box verification: Korn-Kraft (exact) vs Crank-Nicolson FDM vs tanh PINN (Vasicek, five gammas);
        exact constrained affine solution; CKLS box-constrained FDM vs parametric PINN; 3-factor Dynamic
        Nelson-Siegel PINN vs its affine semi-closed form; explicit-Euler CFL; tanh vs ReLU.
Part B  myopic / intertemporal-hedging decomposition across gamma and horizon (and along r for CKLS).
Part C  weekly-rebalanced backtest 2017-2024 of (1) rolling Markowitz, (2) Zhou-Li LQ, (3) SDE-Net + unconstrained
        HJB, (4) LDE-Net + uncertainty-capped constrained PINN-HJB, plus benchmarks and a gamma sweep.
Everything used in the test window is fitted on 2005-2016 only. Trained PINNs are cached in results/models.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import torch

from common import INK_2, PALETTE, RESULTS, plt, save_figure, save_table, source_note, standard_calibration, timer

from src.data_loader import DT_DAILY, MATURITIES_MONTHS, MarketData, load_market_data
from src.lde_net import LDENet, LDENetConfig, train_ldenet
from src.portfolio_control import (
    DNSHJB, HJBPINN, DualMomentForecaster, PINNConfig, ShortRateHJB, ThreeAssetMarket, ZhouLiLQ,
    build_asset_returns, constrained_affine_vasicek, explicit_stability_limit, korn_kraft_g, korn_kraft_policy,
    korn_kraft_psi, markowitz_weights, performance_metrics, run_backtest, solve_box_qp, solve_hjb_fdm,
)
from src.portfolio_control.backtest import static_strategy
from src.sde_models.short_rates import vasicek_B, vasicek_mean
from src.sde_models.yield_curve import DynamicNelsonSiegel, calibrate_lambda_vasicek, nelson_siegel_loadings

TRAIN_END, TEST_START = "2016-12-31", "2017-01-01"
GAMMAS = (-2.0, -0.5, 0.0, 0.5, 0.75)
GAMMA_EVAL = -2.0            # relative risk aversion 3, lambda_MV = 3
PIBAR = 1.5                  # leverage box K = [0, pibar]^2
CAP_RANGE, ETA_RANGE = (0.70, 1.55), (-0.05, 0.20)
R_CKLS = (0.0, 0.08)
SHRINK = 0.25                # weight on the network drift forecast (a priori, not tuned)
WINDOW = 20                  # input window of the equity networks (trading days)
COST_BP, REBAL = 5.0, 5
VER_CFG = PINNConfig(adam_steps=3000, lbfgs_iters=500)
MODELS = RESULTS / "models"
MODELS.mkdir(exist_ok=True)
torch.set_num_threads(8)


def rel_l2(a, b):
    return float(np.linalg.norm(np.asarray(a) - b) / np.linalg.norm(b))


def rel_linf(a, b):
    return float(np.max(np.abs(np.asarray(a) - b)) / np.max(np.abs(b)))


def trained_pinn(label: str, problem, config: PINNConfig = VER_CFG) -> HJBPINN:
    pinn = HJBPINN(problem, config)
    key = hashlib.sha1(json.dumps(pinn.describe(), sort_keys=True, default=str).encode()).hexdigest()[:12]
    path = MODELS / f"pinn_{label}_{key}.pt"
    if path.exists():
        return pinn.load(path)
    with timer(f"PINN {label}"):
        pinn.train()
    pinn.save(path)
    return pinn


# =========================================================================== set-up
def setup(market):
    train = MarketData(market.yields.loc[:TRAIN_END], market.sp500.loc[:TRAIN_END], market.source)
    cal = standard_calibration(train)
    vas, ckls = cal["vasicek"].params, cal["ckls"].params
    lam = calibrate_lambda_vasicek(vas, train.short_rate.to_numpy(), train.yields["5Y"].to_numpy(), 5.0)
    R = build_asset_returns(market.yields, market.sp500)
    Rt = R.loc[:TRAIN_END]
    eta_s = float((Rt.equity - Rt.cash).mean() * 252)
    sigma_s = float(Rt.equity.std() * np.sqrt(252))
    rho = float(-np.corrcoef(Rt.bond, Rt.equity)[0, 1])
    # Bond calibrated to realised volatility: a one-factor model with kappa ~ 0.15 gives the 5y zero a volatility
    # B(5) sigma_r well below the realised one (long yields move more than the short-rate model implies). Use the
    # effective loading B_eff = realised vol / RMS sigma_r(r_t) and rescale lambda_r so that the term premium
    # -lambda_r B sigma_r implied by the 5Y yield moment is unchanged (the bond's Sharpe ratio falls accordingly).
    vol_b = float(Rt.bond.std() * np.sqrt(252))
    r_tr = train.short_rate.to_numpy()
    markets = {}
    for name, p in (("vasicek", vas), ("ckls", ckls)):
        base = ThreeAssetMarket(p, lam, eta_s, sigma_s, rho)
        b_eff = vol_b / float(np.sqrt(np.mean(base.sigma_r(r_tr) ** 2)))
        markets[name] = ThreeAssetMarket(p, lam * base.B_bond / b_eff, eta_s, sigma_s, rho, duration=b_eff)
    m_vas, m_ckls = markets["vasicek"], markets["ckls"]
    B_model = ThreeAssetMarket(vas, lam, eta_s, sigma_s, rho).B_bond
    inputs = pd.Series({
        "Vasicek kappa": vas.kappa, "Vasicek theta": vas.theta, "Vasicek sigma": vas.sigma,
        "CKLS sigma": ckls.sigma, "CKLS gamma": ckls.gamma, "lambda_r (5Y yield moment)": lam,
        "model duration B(tau_B = 5y)": B_model, "one-factor bond volatility B(5) sigma": B_model * vas.sigma,
        "effective duration B_eff (Vasicek, realised-vol matched)": m_vas.B_bond,
        "effective duration B_eff (CKLS)": m_ckls.B_bond,
        "effective lambda_r (Vasicek)": m_vas.lambda_r, "effective lambda_r (CKLS)": m_ckls.lambda_r,
        "bond premium eta_B (model)": float(m_vas.eta(np.array(0.0))[0]),
        "bond volatility (model, calibrated)": m_vas.B_bond * vas.sigma,
        "realised bond excess return": float((Rt.bond - Rt.cash).mean() * 252),
        "realised bond volatility": float(Rt.bond.std() * np.sqrt(252)),
        "equity premium eta_S": eta_s, "equity volatility sigma_S": sigma_s,
        "rho = -corr(bond, equity)": rho, "evaluation gamma": GAMMA_EVAL, "leverage cap pibar": PIBAR,
        "drift shrinkage weight": SHRINK, "cost (bp per unit turnover)": COST_BP, "rebalance (days)": REBAL,
    }, name="value")
    return train, cal, m_vas, m_ckls, R, inputs


# =========================================================================== Part A
def part_a(train, m_vas, m_ckls) -> pd.DataFrame:
    vas = m_vas.params
    sd = vas.sigma / np.sqrt(2 * vas.kappa)
    dom = (vas.theta - 6 * sd, vas.theta + 6 * sd)
    pinn_dom = (vas.theta - 4 * sd, vas.theta + 4 * sd)
    tt = np.linspace(0.0, 0.95, 20)[:, None]
    rr = np.linspace(vas.theta - 3 * sd, vas.theta + 3 * sd, 41)[None, :]
    rows, keep = [], {}

    def add(case, gamma, solver, quantity, approx, exact):
        rows.append({"case": case, "gamma": gamma, "solver": solver, "quantity": quantity,
                     "rel_L2": rel_l2(approx, exact), "rel_Linf": rel_linf(approx, exact)})

    # A1 Korn-Kraft vs FDM vs PINN
    for g in GAMMAS:
        fdm = solve_hjb_fdm(m_vas, g, 1.0, *dom, n_r=201, n_t=400)
        pinn = trained_pinn(f"vasicek_g{g:+.2f}", ShortRateHJB(m_vas, g, 1.0, pinn_dom))
        g_ex, psi_ex = korn_kraft_g(m_vas, g, tt, rr, 1.0), korn_kraft_psi(m_vas, g, tt, rr, 1.0)
        psir_ex = vasicek_B(vas.kappa, 1.0 - tt) + 0.0 * rr
        for solver, gg, ps, pr in (("Crank-Nicolson", fdm.g_at(tt, rr), fdm.psi_at(tt, rr), fdm.psi_r_at(tt, rr)),
                                   ("PINN (tanh)", pinn.g(tt, rr), pinn.psi(tt, rr), pinn.grad(tt, rr)[..., 0])):
            add("Vasicek unconstrained (Korn-Kraft)", g, solver, "g", gg, g_ex)
            add("Vasicek unconstrained (Korn-Kraft)", g, solver, "psi", ps, psi_ex)
            add("Vasicek unconstrained (Korn-Kraft)", g, solver, "psi_r (hedging signal)", pr, psir_ex)
        keep[g] = (fdm, pinn)

    # A2 constrained Vasicek
    psi_K, _ = constrained_affine_vasicek(m_vas, -2.0, 1.0, 0.0, PIBAR)
    fdm_K = solve_hjb_fdm(m_vas, -2.0, 1.0, *dom, n_r=201, n_t=400, lo=0.0, hi=PIBAR)
    pinn_K = trained_pinn("vasicek_box", ShortRateHJB(m_vas, -2.0, 1.0, pinn_dom, box=(0.0, PIBAR)))
    ex = psi_K(tt, rr)
    for solver, ps in (("Crank-Nicolson", fdm_K.psi_at(tt, rr)), ("PINN (tanh)", pinn_K.psi(tt, rr))):
        add("Vasicek box [0,1.5]^2 (exact affine)", -2.0, solver, "g", np.exp(-2 * ps), np.exp(-2 * ex))
        add("Vasicek box [0,1.5]^2 (exact affine)", -2.0, solver, "psi", ps, ex)

    # A3 CKLS constrained: fine FDM vs the parametric (cap, eta_S) PINN used by strategy (4)
    cap_pinn = cap_pinn_for(m_ckls, -2.0)
    rk = np.linspace(0.0005, 0.06, 41)[None, :]
    for cap in (PIBAR, 0.9):
        fdm_c = solve_hjb_fdm(m_ckls, -2.0, 1.0, 0.0, 0.10, n_r=801, n_t=800, lo=0.0, hi=cap)
        p = [cap, m_ckls.eta_s]
        case = f"CKLS box [0,{cap:g}]^2 (fine FDM reference)"
        add(case, -2.0, "PINN (tanh, parametric cap/eta_S)", "g", cap_pinn.g(tt, rk, p), fdm_c.g_at(tt, rk))
        add(case, -2.0, "PINN (tanh, parametric cap/eta_S)", "psi", cap_pinn.psi(tt, rk, p), fdm_c.psi_at(tt, rk))
        inner = rk[:, rk[0] >= 0.005]
        add(case + ", r >= 0.5%", -2.0, "PINN (tanh, parametric cap/eta_S)", "psi", cap_pinn.psi(tt, inner, p),
            fdm_c.psi_at(tt, inner))
        add(case, -2.0, "PINN (tanh, parametric cap/eta_S)", "policy (max abs error)",
            cap_pinn.policy(tt, rk, p)["total"], fdm_c.policy(tt, rk)["total"])
        rows[-1]["rel_L2"] = rows[-1]["rel_Linf"] = float(np.max(np.abs(cap_pinn.policy(tt, rk, p)["total"]
                                                                          - fdm_c.policy(tt, rk)["total"])))
        if cap == PIBAR:
            keep["ckls_fdm"] = fdm_c

    # A4 Dynamic Nelson-Siegel, 3-D state
    rows += dns_verification(train, m_vas)

    # A5 explicit Euler CFL, A6 tanh vs ReLU
    cfl_figure(m_vas, dom)
    rows += relu_vs_tanh(m_ckls, keep["ckls_fdm"])
    verification_figure(m_vas, keep, tt, rr)
    return pd.DataFrame(rows)


def cap_pinn_for(m_ckls, gamma):
    prob = ShortRateHJB(m_ckls, gamma, 1.0, R_CKLS, cap_range=CAP_RANGE, eta_s_range=ETA_RANGE)
    return trained_pinn(f"ckls_cap_g{gamma:+.2f}", prob)


def dns_verification(train, m_vas) -> list:
    fit = DynamicNelsonSiegel(MATURITIES_MONTHS).fit(train.yields, DT_DAILY)
    F = fit.factors.to_numpy()
    resid = F[1:] - fit.var_const - F[:-1] @ fit.var_phi.T
    white = np.linalg.solve(np.linalg.cholesky(fit.var_cov), resid.T).T
    eq = np.log(train.sp500["close"]).diff().to_numpy()[1:]
    rho_z = np.array([np.corrcoef(eq, white[:, i])[0, 1] for i in range(3)])
    eta = np.array([float(m_vas.eta(np.array(0.0))[0]), m_vas.eta_s])
    lo, hi = F.mean(0) - 2.5 * F.std(0), F.mean(0) + 2.5 * F.std(0)
    prob = DNSHJB(fit.ou_kappa, fit.ou_mean, fit.ou_vol, nelson_siegel_loadings([3.0])[0],
                  nelson_siegel_loadings([60.0])[0], 5.0, eta, m_vas.sigma_s, rho_z, -2.0, 1.0, lo, hi,
                  box=(0.0, PIBAR))
    pinn = trained_pinn("dns3d", prob)
    exact = prob.affine_solution()
    rng = np.random.default_rng(0)
    t = rng.uniform(0, 0.95, 3000)
    z = lo + 0.2 * (hi - lo) + 0.6 * (hi - lo) * rng.uniform(size=(3000, 3))
    ps, pe = pinn.psi(t, z), exact(t, z)
    case = "Dynamic Nelson-Siegel 3-D, box [0,1.5]^2 (affine semi-closed form)"
    return [{"case": case, "gamma": -2.0, "solver": "PINN (tanh)", "quantity": q, "rel_L2": rel_l2(a, b),
             "rel_Linf": rel_linf(a, b)} for q, a, b in (("g", np.exp(-2 * ps), np.exp(-2 * pe)), ("psi", ps, pe))]


def cfl_figure(m_vas, dom) -> None:
    dt_star = explicit_stability_limit(m_vas, *dom, 201)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, f in enumerate((0.5, 0.95, 1.05, 2.0)):
        n_t = int(np.ceil(1.0 / (f * dt_star)))
        res = solve_hjb_fdm(m_vas, -2.0, 1.0, *dom, n_r=201, n_t=n_t, scheme="explicit", record_sup=True)
        sup = np.array(res.sup_norm)
        ax.plot(np.linspace(0, 1, len(sup)), sup, color=PALETTE[i], lw=1.4, label=f"explicit Euler, dt = {f:g} dt*")
    n_t = int(np.ceil(1.0 / (2.0 * dt_star)))
    cn = solve_hjb_fdm(m_vas, -2.0, 1.0, *dom, n_r=201, n_t=n_t, record_sup=True)
    ax.plot(np.linspace(0, 1, len(cn.sup_norm)), cn.sup_norm, "k--", lw=1.4, label="Crank-Nicolson, dt = 2 dt*")
    ax.set(yscale="log", xlabel="time to horizon T - t (years)", ylabel=r"$\sup_r |g|$",
           title=f"CFL: forward Euler needs dt <= dr^2 / sigma^2 = {dt_star:.4f}; CN is unconditionally stable")
    ax.legend(fontsize=8)
    save_figure(fig, "exp4_cfl_stability")


def relu_vs_tanh(m_ckls, fdm) -> list:
    rows, nets = [], {}
    r = np.linspace(0.0005, 0.06, 200)
    for act in ("tanh", "relu"):
        cfg = PINNConfig(adam_steps=3000, lbfgs_iters=500, activation=act)
        nets[act] = trained_pinn(f"ckls_box_{act}",
                                 ShortRateHJB(m_ckls, -2.0, 1.0, R_CKLS, box=(0.0, PIBAR)), cfg)
    tt = np.linspace(0.0, 0.95, 20)[:, None]
    rk = np.linspace(0.0005, 0.06, 41)[None, :]
    logg_fdm = -2.0 * fdm.psi_at(0.0, r)
    curv_fdm = np.gradient(np.gradient(logg_fdm, r), r)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(100 * r, -2.0 * fdm.psi_at(0.0, r), color=INK_2, lw=2.4, alpha=0.5, label="Crank-Nicolson (fine)")
    for i, (act, net) in enumerate(nets.items()):
        axes[0].plot(100 * r, np.log(net.g(0.0, r)), color=PALETTE[i], lw=1.4, label=f"PINN {act}")
        curv = -2.0 * net.second_derivative(0.0, r)[..., 0]
        axes[1].plot(100 * r, curv, color=PALETTE[i], lw=1.4, label=f"PINN {act} (autograd)")
        res = np.sqrt(np.mean(net.residual_numpy(tt, rk) ** 2))
        rows += [{"case": "CKLS box [0,1.5]^2: activation check", "gamma": -2.0, "solver": f"PINN ({act})",
                  "quantity": q, "rel_L2": rel_l2(a, b), "rel_Linf": rel_linf(a, b)}
                 for q, a, b in (("g", net.g(tt, rk), fdm.g_at(tt, rk)), ("psi", net.psi(tt, rk), fdm.psi_at(tt, rk)))]
        rows.append({"case": "CKLS box [0,1.5]^2: activation check", "gamma": -2.0, "solver": f"PINN ({act})",
                     "quantity": "RMS PDE residual", "rel_L2": res, "rel_Linf": np.nan})
    axes[1].plot(100 * r, curv_fdm, color=INK_2, lw=2.4, alpha=0.5, label="Crank-Nicolson (finite differences)")
    axes[0].set(xlabel="short rate r (%)", ylabel="log g(0, r)", title="Value function at t = 0 (CKLS, box-constrained)")
    axes[1].set(xlabel="short rate r (%)", ylabel=r"$\partial^2_r \log g$", yscale="symlog",
                title="ReLU networks have zero curvature: d^2/dr^2 vanishes identically")
    axes[0].legend()
    axes[1].legend()
    save_figure(fig, "exp4_relu_vs_tanh")
    return rows


def verification_figure(m_vas, keep, tt, rr) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    r = rr[0]
    for i, g in enumerate((-2.0, 0.5)):
        fdm, pinn = keep[g]
        axes[0].plot(100 * r, korn_kraft_g(m_vas, g, 0.0, r, 1.0), color=PALETTE[i], lw=3, alpha=0.35,
                     label=f"Korn-Kraft, gamma = {g:g}")
        axes[0].plot(100 * r, fdm.g_at(0.0, r), "--", color=PALETTE[i], lw=1.2, label="Crank-Nicolson")
        axes[0].plot(100 * r, pinn.g(0.0, r), ":", color="k", lw=1.2, label="PINN" if i == 0 else None)
    axes[0].set(xlabel="r (%)", ylabel="g(0, r)", title="Value function factor g at t = 0")
    axes[0].legend(fontsize=7)
    t = np.linspace(0, 1, 60)
    for i, g in enumerate(GAMMAS):
        fdm, pinn = keep[g]
        axes[1].plot(1 - t, vasicek_B(m_vas.kappa, 1 - t), color=INK_2, lw=3, alpha=0.3, label="exact B(T-t)" if i == 0 else None)
        axes[1].plot(1 - t, pinn.grad(t, m_vas.theta)[..., 0], color=PALETTE[i], lw=1.2, label=f"PINN, gamma = {g:g}")
    axes[1].set(xlabel="T - t (years)", ylabel=r"$\psi_r$", title=r"Hedging signal $\psi_r$ = B(T - t) for every gamma")
    axes[1].legend(fontsize=7)
    fdm, pinn = keep[-2.0]
    err = np.abs(pinn.g(tt, rr) / korn_kraft_g(m_vas, -2.0, tt, rr, 1.0) - 1.0)
    im = axes[2].pcolormesh(100 * rr[0], tt[:, 0], np.log10(err + 1e-12), cmap="Blues_r", shading="auto")
    fig.colorbar(im, ax=axes[2], label="log10 |g_PINN / g_exact - 1|")
    axes[2].set(xlabel="r (%)", ylabel="t", title="PINN relative error, gamma = -2")
    save_figure(fig, "exp4_verification")


# =========================================================================== Part B
def part_b(m_vas, m_ckls) -> None:
    tau = np.linspace(0.0, 10.0, 201)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    for i, g in enumerate(GAMMAS):
        kk = korn_kraft_policy(m_vas, g, 10.0 - tau, 10.0)
        axes[0].plot(tau, kk["hedge"][:, 0], color=PALETTE[i], label=f"gamma = {g:g}")
        _, pol = constrained_affine_vasicek(m_vas, g, 10.0, 0.0, PIBAR, n_tau=2001)
        w = pol(10.0 - tau)
        axes[2].plot(tau, w[:, 1], color=PALETTE[i], label=f"equity, gamma = {g:g}")
        axes[2].plot(tau, w[:, 0], "--", color=PALETTE[i], lw=1.0)
    axes[0].axhline(0, color=INK_2, lw=0.8)
    axes[0].set(xlabel="T - t (years)", ylabel="bond hedging demand",
                title=r"Hedge $-\frac{\gamma}{1-\gamma}\frac{B(T-t)}{B(\tau_B)}$ (Korn-Kraft)")
    axes[0].legend(fontsize=7.5)
    gg = np.linspace(-4, 0.9, 120)
    kk = np.array([korn_kraft_policy(m_vas, g, 0.0, 1.0)["total"] for g in gg])
    my = np.array([korn_kraft_policy(m_vas, g, 0.0, 1.0)["myopic"] for g in gg])
    axes[1].plot(gg, kk[:, 0], color=PALETTE[0], label="bond, total")
    axes[1].plot(gg, my[:, 0], ":", color=PALETTE[0], label="bond, myopic")
    axes[1].plot(gg, kk[:, 1], color=PALETTE[1], label="equity, total")
    axes[1].axhspan(0, PIBAR, color=PALETTE[2], alpha=0.12, label="box K = [0, 1.5]")
    axes[1].set(yscale="log", xlabel="gamma (relative risk aversion 1 - gamma)", ylabel="weight (log scale)",
                title="Unconstrained leverage blows up like 1/(1 - gamma)")
    axes[1].legend(fontsize=7.5)
    axes[2].set(xlabel="T - t (years)", ylabel="weight", ylim=(-0.05, 1.6),
                title="Box-constrained optimum (exact); bond (dashed) at the 1.5 cap for all gamma")
    axes[2].legend(fontsize=7, ncol=1)
    save_figure(fig, "exp4_hedging_decomposition")

    # along the short-rate axis for CKLS
    r = np.linspace(0.001, 0.07, 120)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for i, g in enumerate((-2.0, 0.5)):
        free = solve_hjb_fdm(m_ckls, g, 1.0, 0.0, 0.12, n_r=601, n_t=400)
        pol = free.policy(0.0, r)
        axes[0].plot(100 * r, pol["myopic"][:, 0], ":", color=PALETTE[i], label=f"myopic, gamma = {g:g}")
        axes[0].plot(100 * r, pol["total"][:, 0], color=PALETTE[i], label=f"total, gamma = {g:g}")
        axes[1].plot(100 * r, pol["hedge"][:, 0], color=PALETTE[i], label=f"FDM hedge, gamma = {g:g}")
        axes[1].plot(100 * r, -(g / (1 - g)) * free.psi_r_at(0.0, r) / m_ckls.B_bond, "--", color="k", lw=0.8,
                     label=r"$-\frac{\gamma}{1-\gamma}\psi_r / B(\tau_B)$" if i == 0 else None)
        boxed = solve_hjb_fdm(m_ckls, g, 1.0, 0.0, 0.12, n_r=601, n_t=400, lo=0.0, hi=PIBAR).policy(0.0, r)
        axes[0].plot(100 * r, boxed["total"][:, 0], "-.", color=PALETTE[i + 2], label=f"box-constrained, gamma = {g:g}")
    axes[0].set(yscale="log", ylim=(1.0, 400.0), xlabel="r (%)", ylabel="bond weight",
                title=r"CKLS: myopic bond demand $\propto 1/\sigma_r(r)$ explodes as r -> 0")
    axes[1].set(xlabel="r (%)", ylabel="bond hedging demand", title="State-dependent hedge (unconstrained, t = 0, T = 1)")
    axes[0].legend(fontsize=7, ncol=2, loc="upper right", title="box-constrained lines coincide at the 1.5 cap",
                   title_fontsize=7)
    axes[1].legend(fontsize=7)
    save_figure(fig, "exp4_ckls_decomposition")


# =========================================================================== Part C
def equity_signals(market, m_vas, R):
    """Drift forecasts and OOD signal for every date, from networks trained on 2005-2016 only."""
    logp = np.log(market.sp500["close"].to_numpy())
    dates = market.sp500.index
    n_train = int(np.searchsorted(dates, pd.Timestamp(TRAIN_END), side="right"))
    scale = float(np.std(np.diff(logp[:n_train])))
    idx = np.arange(WINDOW - 1, len(logp))
    X = np.stack([logp[t - WINDOW + 1: t + 1] - logp[t] for t in idx]) / scale
    tr = idx + 5 < n_train
    Y = np.stack([logp[t + 1: t + 6] - logp[t] for t in idx[tr]]) / scale
    out = pd.DataFrame(index=dates[idx])
    r = market.short_rate.reindex(out.index).to_numpy()
    for name, alpha in (("lde", 1.5), ("sde", 2.0)):
        model = LDENet(LDENetConfig(input_dim=WINDOW, horizon=5, alpha=alpha))
        path = MODELS / f"equity_{name}_alpha{alpha}_w{WINDOW}_{n_train}.pt"
        if path.exists():
            model.load_state_dict(torch.load(path))
            model.eval()
        else:
            with timer(f"equity {name}"):
                train_ldenet(model, X[tr], Y, epochs=40, seed=42)
            torch.save(model.state_dict(), path)
        mean, _, g = model.predict(torch.as_tensor(X, dtype=torch.float32), n_mc=20, seed=0)
        log_drift = scale * mean.numpy()[:, 4] * 252 / 5
        excess = log_drift + 0.5 * m_vas.sigma_s ** 2 - r
        out[f"eta_{name}"] = np.clip(SHRINK * excess + (1 - SHRINK) * m_vas.eta_s, *ETA_RANGE)
        out[f"g_{name}"] = g.numpy()
    return out


def year_fraction(date) -> float:
    return min((date.dayofyear - 1) / 365.0, 0.999)


def part_c(market, cal, m_vas, m_ckls, R):
    signals = equity_signals(market, m_vas, R)
    r_series = market.short_rate
    vas = m_vas.params
    S0 = m_vas.Sigma(np.array(vas.theta))
    B = m_ckls.B_bond               # the moment forecaster is CKLS, so use the CKLS bond loading
    forecaster = DualMomentForecaster(m_ckls.params, REBAL / 252).fit()
    start, end = R.loc[TEST_START:].index[0], R.index[-1]
    pinns = {g: cap_pinn_for(m_ckls, g) for g in GAMMAS}

    def markowitz(date, X, w):
        r = float(r_series.loc[date])
        _, var = forecaster.moments(np.array([r]))
        sig_r = float(np.sqrt(var[0] / (REBAL / 252)))
        eta = np.array([-m_ckls.lambda_r * B * sig_r, signals.loc[date, "eta_lde"]])
        S = np.array([[-B * sig_r, 0.0], [m_vas.sigma_s * m_vas.rho, m_vas.sigma_s * m_vas.rho_perp]])
        return {"weights": markowitz_weights(eta, S @ S.T, 1.0 - GAMMA_EVAL, 0.0, PIBAR), "sigma_r_hat": sig_r}

    lq_state = {}

    def zhou_li(date, X, w):
        year = date.year
        if lq_state.get("year") != year:
            t_grid = np.linspace(0.0, 1.0, 253)
            r0 = float(r_series.loc[date])
            rates = vasicek_mean(vas, r0, t_grid)
            lq_state.update(year=year, lq=ZhouLiLQ(m_vas.eta(np.array(r0)), S0, t_grid, rates, x0=X,
                                                   target_excess=0.05), t0=year_fraction(date))
        t = (year_fraction(date) - lq_state["t0"]) / (1.0 - lq_state["t0"])
        return {"weights": lq_state["lq"].weights(t, X, 0.0, PIBAR)}

    def sde_net_unconstrained(date, X, w):
        m = ThreeAssetMarket(vas, m_vas.lambda_r, float(signals.loc[date, "eta_sde"]), m_vas.sigma_s, m_vas.rho,
                             duration=m_vas.B_bond)
        pol = korn_kraft_policy(m, GAMMA_EVAL, year_fraction(date), 1.0)
        total = np.clip(pol["total"], -5.0, 5.0)
        return {"weights": total, "myopic_bond": pol["myopic"][0], "hedge_bond": pol["hedge"][0],
                "clip_binds": float(np.any(np.abs(pol["total"]) > 5.0))}

    def lde_pinn(gamma):
        pinn = pinns[gamma]

        def decide(date, X, w):
            g = float(signals.loc[date, "g_lde"])
            cap = PIBAR * (1.0 - 0.5 * g)
            r = float(np.clip(r_series.loc[date], *R_CKLS))
            pol = pinn.policy(year_fraction(date), r, [cap, float(signals.loc[date, "eta_lde"])])
            return {"weights": pol["total"], "myopic_bond": float(pol["myopic"][0]),
                    "hedge_bond": float(pol["hedge"][0]), "cap": cap, "g_lde": g}
        return decide

    S_train, eta_train = m_vas.Sigma(np.array(vas.theta)), m_vas.eta(np.array(vas.theta))
    merton_box, _ = solve_box_qp(eta_train, (1 - GAMMA_EVAL) * S_train @ S_train.T, 0.0, PIBAR)
    strategies = {
        "(1) Rolling Markowitz (dual-NN rates, LDE-Net drift)": markowitz,
        "(2) Zhou-Li LQ mean-variance": zhou_li,
        "(3) SDE-Net + unconstrained HJB": sde_net_unconstrained,
        "(4) LDE-Net + capped PINN-HJB": lde_pinn(GAMMA_EVAL),
        "100% cash": static_strategy([0.0, 0.0]),
        "100% equity": static_strategy([0.0, 1.0]),
        "60/40 equity/bond": static_strategy([0.4, 0.6]),
        "Static constrained Merton": static_strategy(merton_box),
    }
    results = {}
    with timer("backtests"):
        for name, fn in strategies.items():
            results[name] = run_backtest(name, R, fn, start, end, REBAL, COST_BP)
    table = pd.DataFrame({n: performance_metrics(res, R.cash, GAMMA_EVAL) for n, res in results.items()}).T
    clip = results["(3) SDE-Net + unconstrained HJB"].info["clip_binds"].mean()
    table.loc["(3) SDE-Net + unconstrained HJB", "share of rebalances where |pi| <= 5 binds"] = clip

    sweep = {}
    for g in GAMMAS:
        res = run_backtest(f"gamma {g:g}", R, lde_pinn(g), start, end, REBAL, COST_BP)
        mt = performance_metrics(res, R.cash, GAMMA_EVAL)
        mt["avg bond weight"], mt["avg equity weight"] = res.weights.mean().to_numpy()
        sweep[f"gamma = {g:g}"] = mt
    return results, table, pd.DataFrame(sweep).T, signals


def backtest_figures(results, signals, market) -> None:
    episodes = (("2020-02-20", "2020-04-30", "COVID"), ("2022-01-03", "2022-10-31", "2022 rates shock"))
    main = list(results)[:4] + ["100% equity", "60/40 equity/bond", "100% cash"]
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for i, name in enumerate(main):
        X = results[name].wealth
        style = "-" if i < 4 else "--"
        axes[0].plot(X.index, X, style, color=PALETTE[i % len(PALETTE)] if i < 4 else [INK_2, PALETTE[5], PALETTE[6]][i - 4],
                     lw=1.4 if i < 4 else 1.0, label=name)
        axes[1].plot(X.index, 100 * (X / X.cummax() - 1), style, lw=1.0,
                     color=PALETTE[i % len(PALETTE)] if i < 4 else [INK_2, PALETTE[5], PALETTE[6]][i - 4])
    for ax in axes:
        for s, e, lbl in episodes:
            ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color=PALETTE[3], alpha=0.10)
    axes[0].set(yscale="log", ylabel="wealth (log scale)",
                title="Out-of-sample wealth 2017-2024 (weekly rebalancing, 5 bp costs, gamma = -2)")
    axes[0].legend(fontsize=7, ncol=2, loc="upper left")
    axes[1].set(ylabel="drawdown (%)")
    fig.text(0.01, -0.01, source_note(market.source), fontsize=7.5, color=INK_2)
    save_figure(fig, "exp4_wealth_drawdown")

    fig, axes = plt.subplots(4, 1, figsize=(10.5, 8), sharex=True)
    for ax, name in zip(axes, list(results)[:4]):
        w = results[name].weights
        ax.plot(w.index, w.bond, color=PALETTE[0], lw=1.0, label="bond")
        ax.plot(w.index, w.equity, color=PALETTE[1], lw=1.0, label="equity")
        ax.set_title(name, fontsize=9)
        ax.set_ylabel("weight")
    axes[0].legend(ncol=2, loc="upper right")
    save_figure(fig, "exp4_weights")

    info = results["(4) LDE-Net + capped PINN-HJB"].info
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.2), sharex=True)
    axes[0].plot(signals.loc[info.index[0]:].index, signals.loc[info.index[0]:, "g_lde"], color=PALETTE[0], lw=0.8)
    axes[0].set(ylabel="g_LDE(X_t)", ylim=(0, 1.05), title="LDE-Net diffusion (OOD) signal")
    w = results["(4) LDE-Net + capped PINN-HJB"].weights
    axes[1].plot(w.index, w.equity, color=PALETTE[2], lw=0.9, label="equity weight")
    axes[1].plot(w.index, w.bond, color=PALETTE[0], lw=2.2, alpha=0.6, label="bond weight")
    axes[1].plot(info.index, info["cap"], "--", color="k", lw=0.8,
                 label=r"cap $\pi_{max}(t) = \bar\pi(1 - 0.5 g)$ (bond sits on it)")
    axes[1].set(ylabel="weight", ylim=(-0.05, 1.85), title="Uncertainty-capped leverage of strategy (4)")
    axes[1].legend(ncol=3, loc="lower left", fontsize=8)
    for ax in axes:
        for s, e, lbl in episodes:
            ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color=PALETTE[3], alpha=0.12)
            ax.text(pd.Timestamp(s), ax.get_ylim()[1] * 0.92, lbl, fontsize=7.5, color=INK_2)
    save_figure(fig, "exp4_uncertainty_cap")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=False)
    for ax, name in zip(axes, ["(3) SDE-Net + unconstrained HJB", "(4) LDE-Net + capped PINN-HJB"]):
        info = results[name].info
        ax.plot(info.index, info["myopic_bond"], color=PALETTE[0], lw=1.0, label="myopic bond demand")
        ax.plot(info.index, info["hedge_bond"], color=PALETTE[1], lw=1.0, label="intertemporal hedge")
        ax.set_title(name, fontsize=9)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("bond weight")
    save_figure(fig, "exp4_realised_decomposition")


def main() -> None:
    market = load_market_data()
    print(f"Experiment 4 on {market.source} data")
    train, cal, m_vas, m_ckls, R, inputs = setup(market)
    save_table(inputs.to_frame(), "exp4_inputs")
    print(inputs.round(5).to_string())
    with timer("part A"):
        ver = part_a(train, m_vas, m_ckls)
        save_table(ver, "exp4_verification", index=False)
    print(ver[ver.quantity.isin(["g", "psi"])].round(5).to_string())
    with timer("part B"):
        part_b(m_vas, m_ckls)
    with timer("part C"):
        results, table, sweep, signals = part_c(market, cal, m_vas, m_ckls, R)
        save_table(table, "exp4_backtest_metrics")
        save_table(sweep, "exp4_gamma_sweep")
        backtest_figures(results, signals, market)
    cols = ["CAGR", "Volatility", "Sharpe", "Sortino", "MaxDrawdown", f"CE_wealth(gamma={GAMMA_EVAL:g})", "AvgGrossLeverage"]
    print(table[cols].round(4).to_string())
    print(sweep[cols].round(4).to_string())


if __name__ == "__main__":
    main()
