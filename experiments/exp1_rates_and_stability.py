"""Experiment 1: short-rate calibration (Vasicek, CIR, Hull-White, CKLS, Dynamic Nelson-Siegel) and the
Feller-condition / discretisation-stability diagnostic.

Outputs: results/exp1_calibration.csv, exp1_dns_fit.csv, exp1_hull_white.csv,
         exp1_hull_white_theta.png, exp1_dns_factors.png, exp1_feller_diagnostic.png, exp1_short_rate.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import PALETTE, INK_2, plt, save_figure, save_table, source_note, standard_calibration, timer

from src.data_loader import DT_DAILY, MATURITIES_MONTHS, MATURITIES_YEARS, load_market_data
from src.sde_models.calibration import calibrate_ckls_gmm, calibrate_hull_white, calibrate_vasicek_mle
from src.sde_models.short_rates import (CIRParams, discretisation_failure_rate, simulate_cir, vasicek_B)
from src.sde_models.yield_curve import DynamicNelsonSiegel, calibrate_lambda_vasicek


def calibration_table(market, cal) -> pd.DataFrame:
    r = market.short_rate.to_numpy()
    free_vas = calibrate_vasicek_mle(r, DT_DAILY)
    free_ckls = calibrate_ckls_gmm(r, DT_DAILY)
    rows = []

    def add(name, res, kind):
        p = res.params
        kappa = float(getattr(p, "kappa"))
        row = {"model": name, "kappa": kappa, "theta": float(p.theta), "sigma": float(p.sigma),
               "gamma_ckls": float(getattr(p, "gamma", {"vasicek": 0.0, "cir": 0.5}.get(kind, np.nan))),
               "half_life_years": np.log(2) / kappa if kappa > 0 else np.inf,
               "log_likelihood": res.log_likelihood}
        if kind == "cir":
            row["feller_ratio"] = p.feller_ratio
        if 0.0 <= kappa <= 1e-6:
            row["note"] = "kappa on the boundary 0: unit root, theta not identified"
        elif kappa < 0.0:
            row["note"] = "explosive drift (beta > 0): unrestricted fit is not mean reverting"
        for k, v in res.std_errors.items():
            row[f"se_{k}"] = v
        rows.append(row)

    add("Vasicek (unrestricted MLE)", free_vas, "vasicek")
    add("Vasicek (theta = mean, kappa >= 0.15)", cal["vasicek"], "vasicek")
    add("CIR (theta = mean, kappa >= 0.15)", cal["cir"], "cir")
    add("CKLS (unrestricted GMM)", free_ckls, "ckls")
    add("CKLS (Vasicek drift, GMM diffusion)", cal["ckls"], "ckls")
    lam = calibrate_lambda_vasicek(cal["vasicek"].params, r, market.yields["5Y"].to_numpy(), 5.0)
    rows.append({"model": "Vasicek market price of risk lambda_r (5Y yield moment)", "kappa": np.nan,
                 "theta": np.nan, "sigma": np.nan, "lambda_r": lam})
    return pd.DataFrame(rows).set_index("model")


def hull_white(market, cal) -> pd.DataFrame:
    vas = cal["vasicek"].params
    dates = [d for d in ("2007-06-29", "2015-12-31", "2021-12-31", "2024-04-30") if pd.Timestamp(d) in market.yields.index]
    if not dates:
        dates = [market.yields.index[-1].strftime("%Y-%m-%d")]
    t = np.linspace(0.0, 29.5, 400)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    rows = []
    for i, d in enumerate(dates):
        par = market.yields.loc[d].to_numpy()
        hw = calibrate_hull_white(MATURITIES_YEARS, par, vas.kappa, vas.sigma)
        mats = np.linspace(0.5, 30.0, 60)
        model_p = hw.zcb_price(0.0, mats, float(hw.curve.forward(0.0)))
        err = np.max(np.abs(model_p / hw.curve.discount(mats) - 1.0))
        rows.append({"date": d, "r0 (instantaneous forward)": float(hw.curve.forward(0.0)),
                     "max |P_HW(0,T)/P_market(0,T) - 1|": err, "theta(0)": float(hw.theta(0.0)),
                     "theta(10y)": float(hw.theta(10.0))})
        axes[0].plot(t, 100 * hw.curve.forward(t), color=PALETTE[i], label=d)
        axes[0].plot(MATURITIES_YEARS, 100 * par, "o", color=PALETTE[i], ms=3.5)
        axes[1].plot(t, 100 * hw.theta(t), color=PALETTE[i], label=d)
    axes[0].set(title="Instantaneous forward curve f(0, t) (dots: par yields)", xlabel="maturity t (years)", ylabel="%")
    axes[1].set(title=r"Hull-White drift $\theta(t) = f_t + a f + \frac{\sigma^2}{2a}(1-e^{-2at})$",
                xlabel="t (years)", ylabel="% per year")
    axes[0].legend()
    fig.text(0.01, -0.02, f"a = {vas.kappa:.3f}, sigma = {vas.sigma:.4f} from the restricted Vasicek fit. "
             + source_note(market.source), fontsize=7.5, color=INK_2)
    save_figure(fig, "exp1_hull_white_theta")
    return pd.DataFrame(rows).set_index("date")


def dns(market) -> pd.DataFrame:
    model = DynamicNelsonSiegel(MATURITIES_MONTHS)
    fit = model.fit(market.yields, DT_DAILY)
    y = market.yields
    proxies = pd.DataFrame({"L": y["10Y"], "S": y["3M"] - y["10Y"], "C": 2 * y["2Y"] - y["3M"] - y["10Y"]})
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.4), sharex=True)
    names = {"L": "level", "S": "slope", "C": "curvature"}
    for ax, col, color in zip(axes, ["L", "S", "C"], PALETTE):
        ax.plot(fit.factors.index, 100 * fit.factors[col], color=color, lw=1.3, label=f"DNS {names[col]} factor")
        ax.plot(proxies.index, 100 * proxies[col], color=INK_2, lw=0.8, alpha=0.7, label="empirical proxy")
        ax.set_ylabel(f"{col} (%)")
        ax.legend(loc="upper right", ncol=2)
    axes[0].set_title("Dynamic Nelson-Siegel factors (lambda = 0.0609 per month) vs empirical proxies")
    fig.text(0.01, -0.01, "Proxies: L ~ 10Y, S ~ 3M - 10Y, C ~ 2 x 2Y - 3M - 10Y. " + source_note(market.source),
             fontsize=7.5, color=INK_2)
    save_figure(fig, "exp1_dns_factors")
    eig = np.linalg.eigvals(fit.ou_kappa)
    out = pd.DataFrame({"rmse_bp": fit.rmse_bp})
    out.loc["corr(L, 10Y)", "rmse_bp"] = np.corrcoef(fit.factors["L"], proxies["L"])[0, 1]
    out.loc["corr(S, 3M-10Y)", "rmse_bp"] = np.corrcoef(fit.factors["S"], proxies["S"])[0, 1]
    out.loc["corr(C, curvature proxy)", "rmse_bp"] = np.corrcoef(fit.factors["C"], proxies["C"])[0, 1]
    for i, e in enumerate(sorted(eig, key=lambda z: z.real)):
        out.loc[f"OU K eigenvalue {i + 1} (real part)", "rmse_bp"] = e.real
    return out.rename(columns={"rmse_bp": "value"})


def feller_diagnostic(cal) -> pd.DataFrame:
    """(a) failure rate of naive Euler vs the Feller ratio; (b) terminal law of each scheme vs the exact one."""
    cir = cal["cir"].params
    kappa, theta = cir.kappa, cir.theta
    ratios = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
    steps = {"daily": 252, "weekly": 52, "monthly": 12}
    rows = []
    for name, n in steps.items():
        for q in ratios:
            sigma = np.sqrt(2 * kappa * theta / q)
            p = CIRParams(kappa, theta, sigma)
            for scheme in ("euler", "full_truncation", "milstein"):
                _, paths = simulate_cir(p, theta, 5.0, 5 * n, 4000, scheme=scheme, seed=7)
                fr = discretisation_failure_rate(paths)
                rows.append({"step": name, "feller_ratio": q, "scheme": scheme, **fr})
    table = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for i, name in enumerate(steps):
        sub = table[(table.step == name) & (table.scheme == "euler")]
        axes[0].plot(sub.feller_ratio, 100 * sub.failure_fraction, "o-", color=PALETTE[i], label=f"naive Euler, {name}")
    ft = table[table.scheme == "full_truncation"].groupby("feller_ratio").failure_fraction.max()
    axes[0].plot(ft.index, 100 * ft.values, "s--", color=PALETTE[3], label="full truncation (all steps)")
    axes[0].axvline(1.0, color=INK_2, lw=0.8, ls=":")
    axes[0].text(1.03, 50, "Feller boundary\n2 kappa theta = sigma^2", fontsize=7.5, color=INK_2)
    axes[0].set(xscale="log", xlabel=r"Feller ratio $2\kappa\theta/\sigma^2$", ylabel="% paths negative / NaN within 5y",
                title="(a) Euler breaks down as the Feller condition fails")
    axes[0].set_xticks(ratios)
    axes[0].set_xticklabels([f"{q:g}" for q in ratios])
    axes[0].minorticks_off()
    axes[0].legend(fontsize=7.5)

    q = 0.4
    p = CIRParams(kappa, theta, np.sqrt(2 * kappa * theta / q))
    _, exact = simulate_cir(p, theta, 2.0, 24, 40_000, scheme="exact", seed=11)
    bins = np.linspace(0, np.quantile(exact[:, -1], 0.995), 70)
    axes[1].hist(100 * exact[:, -1], bins=100 * bins, density=True, color=INK_2, alpha=0.35, label="exact (non-central chi-square)")
    for i, scheme in enumerate(("euler", "full_truncation", "milstein")):
        _, paths = simulate_cir(p, theta, 2.0, 24, 40_000, scheme=scheme, seed=11)
        terminal = paths[:, -1]
        ok = np.isfinite(paths).all(1)
        h, e = np.histogram(100 * terminal[ok], bins=100 * bins, density=True)
        lbl = {"euler": f"naive Euler ({100 * (1 - ok.mean()):.0f}% NaN paths dropped)",
               "full_truncation": "full truncation", "milstein": "reflected Milstein"}[scheme]
        axes[1].step(e[:-1], h, where="post", color=PALETTE[i], lw=1.4, label=lbl)
        rows.append({"step": "monthly", "feller_ratio": q, "scheme": scheme + " (terminal)",
                     "mean_bias_bp": 1e4 * (np.nanmean(terminal[ok]) - exact[:, -1].mean()), **discretisation_failure_rate(paths)})
    axes[1].set(xlabel="r after 2 years (%)", ylabel="density", title=f"(b) Terminal law, Feller ratio {q}, monthly steps")
    axes[1].legend(fontsize=7.5)
    axes[1].set_ylim(0, None)
    save_figure(fig, "exp1_feller_diagnostic")
    return pd.DataFrame(rows)


def short_rate_plot(market, cal) -> None:
    r = market.short_rate
    vas, cir = cal["vasicek"].params, cal["cir"].params
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(r.index, 100 * r, color=PALETTE[0], lw=1.0, label="3-month T-bill (short-rate proxy)")
    sd_v = vas.stationary_std
    ax.axhline(100 * vas.theta, color=INK_2, lw=0.8, ls="--", label=f"theta = {100 * vas.theta:.2f}%")
    ax.fill_between(r.index, 100 * (vas.theta - 2 * sd_v), 100 * (vas.theta + 2 * sd_v), color=PALETTE[0], alpha=0.08,
                    label="Vasicek stationary +-2 sd")
    ax.set(ylabel="%", title=f"Short rate {r.index[0]:%Y}-{r.index[-1]:%Y}: near-unit-root dynamics "
           f"(restricted half-life {np.log(2) / vas.kappa:.1f}y; CIR Feller ratio {cir.feller_ratio:.2f})")
    ax.legend(ncol=3, loc="upper left")
    save_figure(fig, "exp1_short_rate")


def main() -> None:
    market = load_market_data()
    print(f"Experiment 1 on {market.source} data, {len(market.yields)} days")
    with timer("calibration"):
        cal = standard_calibration(market)
        table = calibration_table(market, cal)
        save_table(table, "exp1_calibration")
    print(table[["kappa", "theta", "sigma", "gamma_ckls", "half_life_years"]].round(5).to_string())
    with timer("hull-white"):
        hw = hull_white(market, cal)
        save_table(hw, "exp1_hull_white")
    print(hw.to_string())
    with timer("dns"):
        save_table(dns(market), "exp1_dns_fit")
    with timer("feller diagnostic"):
        fd = feller_diagnostic(cal)
        save_table(fd, "exp1_feller_diagnostic", index=False)
    print(fd[fd.scheme.str.contains("terminal")].round(4).to_string())
    short_rate_plot(market, cal)


if __name__ == "__main__":
    main()
