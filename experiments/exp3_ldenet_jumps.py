"""Experiment 3: chaos diagnostics and Levy-driven neural SDE forecasting of the S&P 500 (Yang et al. 2023).

1. Cao's E1/E2 (embedding dimension m*) and Wolf's largest Lyapunov exponent on the training window.
2. 1-4 day forecasts on the out-of-sample window: random walk, ARIMA(p,1,0), LSTM, SDE-Net (alpha = 2,
   Gaussian) and LDE-Net with alpha in {1.3, 1.5, 1.6, 1.8}; MSE / RMSE / MAE of the percentage price error,
   neural models averaged over three seeds.
3. The LDE-Net diffusion (OOD) signal g(x0) through the test window (COVID crash, 2022).

Representation: inputs are the last m* log prices relative to the current one, scaled by the training
standard deviation of daily log returns; targets are the next 1..4 relative log prices. Training window
2005-2016, test window 2017-2024 (identical to experiment 4). Level-based min-max inputs would put most
of the test window outside the training range (the index doubled after 2016).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from common import INK_2, PALETTE, plt, save_figure, save_table, source_note, timer

from src.data_loader import load_market_data
from src.lde_net import (LDENet, LDENetConfig, LSTMForecaster, cao_embedding, fit_ar_differences,
                         forecast_ar_differences, train_ldenet, train_lstm, wolf_lyapunov)
from src.lde_net.chaos_embedding import normalize_series

TRAIN_END = "2016-12-31"
HORIZON = 4
SEEDS = (42, 43, 44)
ALPHAS = (1.3, 1.5, 1.6, 1.8)
EPOCHS = 40
torch.set_num_threads(8)


def windows(logp: np.ndarray, m: int, scale: float):
    """X[i] = (logp[t-m+1..t] - logp[t]) / scale, Y[i] = (logp[t+1..t+H] - logp[t]) / scale for origins t."""
    idx = np.arange(m - 1, len(logp) - HORIZON)
    X = np.stack([logp[t - m + 1: t + 1] - logp[t] for t in idx]) / scale
    Y = np.stack([logp[t + 1: t + 1 + HORIZON] - logp[t] for t in idx]) / scale
    return X, Y, idx


def metrics(pred_logp: np.ndarray, true_logp: np.ndarray) -> dict:
    err = 100.0 * (np.exp(pred_logp - true_logp) - 1.0)      # percentage price error
    out = {}
    for h in range(HORIZON):
        e = err[:, h]
        out.update({f"MSE_h{h + 1}": np.mean(e ** 2), f"RMSE_h{h + 1}": np.sqrt(np.mean(e ** 2)),
                    f"MAE_h{h + 1}": np.mean(np.abs(e))})
    return out


def chaos(train_norm: np.ndarray) -> tuple[int, pd.DataFrame]:
    cao = cao_embedding(train_norm, max_dim=35)
    m_star = int(np.clip(cao.m_star, 5, 30))
    wolf = wolf_lyapunov(train_norm, m_star, evolve=5)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    axes[0].plot(cao.dims[: len(cao.E1)], cao.E1, "o-", color=PALETTE[0], ms=3.5, label="E1(m)")
    axes[0].plot(cao.dims[: len(cao.E2)], cao.E2, "s-", color=PALETTE[1], ms=3.5, label="E2(m)")
    axes[0].axvline(m_star, color=INK_2, ls=":", lw=0.9)
    axes[0].text(m_star + 0.5, 0.3, f"m* = {cao.m_star}", color=INK_2, fontsize=8)
    dev = float(np.max(np.abs(np.asarray(cao.E2) - 1.0)))
    verdict = "E2 ~ 1 for all m: stochastic signature" if dev < 0.1 else f"E2 departs from 1 (max {dev:.2f})"
    axes[0].set(xlabel="embedding dimension m", ylabel="ratio", ylim=(0, 1.2), title=f"Cao (1997): {verdict}")
    axes[0].legend()
    run = wolf.running_estimate
    axes[1].plot(np.arange(1, len(run) + 1), run, color=PALETTE[2])
    axes[1].axhline(0, color=INK_2, lw=0.8)
    axes[1].set(xlabel="replacement step", ylabel=r"running $\lambda_{max}$ (per day)",
                title=f"Wolf et al. (1985): lambda_max = {wolf.lyapunov:.3f}/day")
    fig.text(0.01, -0.02, "S&P 500 close (min-max normalised), training window 2005-2016.", fontsize=7.5, color=INK_2)
    save_figure(fig, "exp3_cao_wolf")
    table = pd.DataFrame({"value": {"m_star (Cao)": cao.m_star, "m used (clipped to [5, 30])": m_star,
                                    "E2 min": float(np.min(cao.E2)), "E2 max": float(np.max(cao.E2)),
                                    "lambda_max (per day, Wolf)": wolf.lyapunov,
                                    "predictability horizon 1/lambda (days)": wolf.horizon,
                                    "Wolf replacements": wolf.n_replacements}})
    return m_star, table


def main() -> None:
    market = load_market_data()
    close = market.sp500["close"]
    logp = np.log(close.to_numpy())
    dates = close.index
    n_train = int(np.searchsorted(dates, pd.Timestamp(TRAIN_END), side="right"))
    print(f"Experiment 3 on {market.source} data; train {dates[0]:%Y-%m-%d}..{dates[n_train - 1]:%Y-%m-%d}, "
          f"test ..{dates[-1]:%Y-%m-%d}")
    with timer("cao + wolf"):
        m, chaos_table = chaos(normalize_series(close.to_numpy()[:n_train]))
        save_table(chaos_table, "exp3_chaos")
    print(chaos_table.to_string())

    scale = float(np.std(np.diff(logp[:n_train])))
    X, Y, origins = windows(logp, m, scale)
    tr = origins + HORIZON < n_train            # targets fully inside the training window
    te = origins >= n_train - 1                 # forecast origins from the last training day onwards
    Xtr, Ytr, Xte = X[tr], Y[tr], X[te]
    o_te = origins[te]
    truth = np.stack([logp[t + 1: t + 1 + HORIZON] for t in o_te])
    base = logp[o_te][:, None]
    preds, rows = {}, []

    preds["Random walk"] = np.repeat(base, HORIZON, 1)
    coef, p = fit_ar_differences(logp[:n_train], max_lag=10)
    preds[f"ARIMA({p},1,0)"] = np.stack([forecast_ar_differences(logp[: t + 1], coef, p, HORIZON) for t in o_te])

    unc = {}
    with timer("neural models"):
        for name, builder in [("LSTM", None), ("SDE-Net (alpha=2)", 2.0)] + [(f"LDE-Net (alpha={a})", a) for a in ALPHAS]:
            runs = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                if builder is None:
                    model = LSTMForecaster(HORIZON, hidden=32)
                    train_lstm(model, Xtr, Ytr, epochs=EPOCHS, seed=seed)
                    with torch.no_grad():
                        out = model(torch.as_tensor(Xte, dtype=torch.float32)).numpy()
                else:
                    model = LDENet(LDENetConfig(input_dim=m, horizon=HORIZON, alpha=builder))
                    train_ldenet(model, Xtr, Ytr, epochs=EPOCHS, seed=seed)
                    mean, std, g = model.predict(torch.as_tensor(Xte, dtype=torch.float32), n_mc=20, seed=seed)
                    out = mean.numpy()
                    if seed == SEEDS[0]:
                        unc[name] = (std.numpy(), g.numpy())
                runs.append(base + scale * out)
                rows.append({"model": name, "seed": seed, **metrics(runs[-1], truth)})
            preds[name] = np.mean(runs, 0)
            print(f"    {name:22s} RMSE_h1 {np.mean([r['RMSE_h1'] for r in rows if r['model'] == name]):.4f}%")
    for name in ("Random walk", f"ARIMA({p},1,0)"):
        rows.append({"model": name, "seed": 0, **metrics(preds[name], truth)})

    per_seed = pd.DataFrame(rows)
    summary = per_seed.groupby("model", sort=False).mean(numeric_only=True).drop(columns="seed")
    sd = per_seed.groupby("model", sort=False).std(numeric_only=True).drop(columns="seed").fillna(0.0)
    for h in range(1, HORIZON + 1):
        summary[f"RMSE_h{h}_sd"] = sd[f"RMSE_h{h}"]
    save_table(summary, "exp3_metrics")
    print(summary[[f"RMSE_h{h}" for h in range(1, HORIZON + 1)]].round(4).to_string())

    # ---- RMSE vs horizon and vs alpha
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    hs = np.arange(1, HORIZON + 1)
    for i, name in enumerate(summary.index):
        vals = summary.loc[name, [f"RMSE_h{h}" for h in hs]].to_numpy(float)
        axes[0].plot(hs, vals, "o-", color=PALETTE[i % len(PALETTE)], ms=4, lw=1.5, label=name)
    axes[0].set(xticks=hs, xlabel="forecast horizon (trading days)", ylabel="RMSE of price forecast (%)",
                title="Out-of-sample error, 2017-2024")
    axes[0].legend(fontsize=7.5)
    alphas = [2.0] + list(ALPHAS)
    names = ["SDE-Net (alpha=2)"] + [f"LDE-Net (alpha={a})" for a in ALPHAS]
    for h, color in zip(hs, PALETTE):
        vals = [summary.loc[n, f"RMSE_h{h}"] for n in names]
        err = [summary.loc[n, f"RMSE_h{h}_sd"] for n in names]
        axes[1].errorbar(alphas, vals, yerr=err, fmt="o-", color=color, ms=4, lw=1.3, capsize=2, label=f"h = {h}")
    axes[1].set(xlabel=r"stability index $\alpha$ of the driving noise", ylabel="RMSE (%)",
                title="Tail index sweep (mean +- sd over 3 seeds)")
    axes[1].legend(ncol=2)
    fig.text(0.01, -0.02, source_note(market.source), fontsize=7.5, color=INK_2)
    save_figure(fig, "exp3_forecast_metrics")

    # ---- forecasts and uncertainty through the test window
    test_dates = dates[o_te]
    std15, g15 = unc["LDE-Net (alpha=1.5)"]
    std2, g2 = unc["SDE-Net (alpha=2)"]
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.8), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})
    pred1 = np.exp(preds["LDE-Net (alpha=1.5)"][:, 0])
    band = np.exp(preds["LDE-Net (alpha=1.5)"][:, 0][:, None] + np.array([-2, 2]) * scale * std15[:, :1])
    axes[0].plot(dates[o_te + 1], np.exp(truth[:, 0]), color=INK_2, lw=0.9, label="S&P 500 close")
    axes[0].plot(dates[o_te + 1], pred1, color=PALETTE[0], lw=0.9, label="LDE-Net (alpha=1.5), 1-day forecast")
    axes[0].fill_between(dates[o_te + 1], band[:, 0], band[:, 1], color=PALETTE[0], alpha=0.2, label="+-2 predictive sd")
    axes[0].set(yscale="log", ylabel="index level", title="One-day-ahead forecasts on the test window")
    axes[0].legend(loc="upper left")
    absret = np.abs(np.diff(logp))[o_te]
    axes[1].plot(test_dates, g15, color=PALETTE[0], lw=1.0, label="LDE-Net g(x0), alpha=1.5")
    axes[1].plot(test_dates, g2, color=PALETTE[1], lw=1.0, alpha=0.8, label="SDE-Net g(x0), alpha=2")
    ax2 = axes[1].twinx()
    ax2.plot(test_dates, pd.Series(100 * absret).rolling(10).mean(), color=INK_2, lw=0.8, alpha=0.6)
    ax2.set_ylabel("10-day mean |return| (%)", color=INK_2)
    ax2.grid(False)
    for start, end, label in (("2020-02-20", "2020-04-30", "COVID crash"), ("2022-01-03", "2022-10-31", "2022 sell-off")):
        axes[1].axvspan(pd.Timestamp(start), pd.Timestamp(end), color=PALETTE[3], alpha=0.12)
        axes[1].text(pd.Timestamp(start), 1.02, label, fontsize=7.5, color=INK_2)
    axes[1].set(ylabel="OOD signal g(x0)", ylim=(0, 1.1), title="Epistemic uncertainty of the diffusion network")
    axes[1].legend(loc="upper right")
    save_figure(fig, "exp3_forecasts_uncertainty")

    calm = (test_dates < pd.Timestamp("2020-02-20")) | (test_dates > pd.Timestamp("2020-06-30"))
    crash = ~calm
    unc_table = pd.DataFrame({
        "mean g(x0) calm": [g15[calm].mean(), g2[calm].mean()],
        "mean g(x0) Feb-Jun 2020": [g15[crash].mean(), g2[crash].mean()],
        "corr(g, |next return|)": [np.corrcoef(g15, absret)[0, 1], np.corrcoef(g2, absret)[0, 1]],
    }, index=["LDE-Net (alpha=1.5)", "SDE-Net (alpha=2)"])
    save_table(unc_table, "exp3_uncertainty")
    print(unc_table.round(3).to_string())


if __name__ == "__main__":
    main()
