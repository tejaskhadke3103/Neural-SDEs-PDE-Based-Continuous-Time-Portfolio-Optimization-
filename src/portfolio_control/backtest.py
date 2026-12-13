r"""Out-of-sample backtest engine for cash / rolling-bond / equity strategies and performance metrics.

Daily simple returns (indexed by the day they are earned):
    cash_t   = r_{t-1} / 252
    bond_t   = -tau_B (y_t - y_{t-1}) + y_{t-1} / 252     (constant-maturity zero rolled daily, first order)
    equity_t = S_t / S_{t-1} - 1                           (S&P 500 price index)
Rebalancing every ``rebalance_every`` trading days at the close, with weights chosen from information up to that
close; weights drift with prices between rebalances; proportional costs ``cost_bp`` per unit of turnover.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def build_asset_returns(yields: pd.DataFrame, sp500: pd.DataFrame, short_col: str = "3M", bond_col: str = "5Y",
                        tau_b: float = 5.0) -> pd.DataFrame:
    r_prev = yields[short_col].shift(1)
    y = yields[bond_col]
    out = pd.DataFrame({
        "cash": r_prev / TRADING_DAYS,
        "bond": -tau_b * y.diff() + y.shift(1) / TRADING_DAYS,
        "equity": sp500["close"].pct_change(),
    })
    return out.dropna()


@dataclass
class BacktestResult:
    name: str
    wealth: pd.Series            # value at each close, starting at x0 the day before the first return
    returns: pd.Series           # daily net portfolio returns
    weights: pd.DataFrame        # target [bond, equity] weights at each rebalance date
    turnover: pd.Series          # one-way turnover at each rebalance
    info: pd.DataFrame           # strategy diagnostics recorded at rebalances


def run_backtest(name: str, returns: pd.DataFrame, decide: Callable, start, end, rebalance_every: int = 5,
                 cost_bp: float = 5.0, x0: float = 1.0) -> BacktestResult:
    r"""Simulate a strategy.

    ``decide(date, wealth, drifted_weights)`` is called at the close of every rebalance date (data up to and
    including ``date`` may be used) and returns a dict with key ``"weights"`` (bond, equity) and optional scalar
    diagnostics. Cash takes the residual 1 - w_B - w_S (negative cash = borrowing at the short rate).
    """
    R = returns.loc[start:end]
    dates = R.index
    prev_dates = returns.index[returns.index.get_indexer(dates) - 1]
    X, w = x0, np.zeros(2)
    wealth, port, w_rows, w_idx, turn, info = [x0], [], [], [], [], []
    cost = cost_bp * 1e-4
    for k, date in enumerate(dates):
        if k % rebalance_every == 0 and X > 0:
            out = decide(prev_dates[k], X, w.copy())
            target = np.asarray(out["weights"], dtype=float)
            tvr = float(np.abs(target - w).sum() + abs((1 - target.sum()) - (1 - w.sum())))
            X *= 1.0 - cost * tvr
            w = target
            w_rows.append(target)
            w_idx.append(prev_dates[k])
            turn.append(tvr)
            info.append({key: val for key, val in out.items() if key != "weights"})
        r_c, r_b, r_e = R.iloc[k].to_numpy()
        rp = r_c + w[0] * (r_b - r_c) + w[1] * (r_e - r_c) if X > 0 else 0.0
        X_new = max(X * (1.0 + rp), 0.0)
        if X_new > 0:
            w = w * np.array([1.0 + r_b, 1.0 + r_e]) / (1.0 + rp)
        port.append(X_new / X - 1.0 if X > 0 else 0.0)
        X = X_new
        wealth.append(X)
    first = returns.index[returns.index.get_indexer(dates[:1]) - 1]
    return BacktestResult(
        name=name,
        wealth=pd.Series(wealth, index=first.append(dates), name=name),
        returns=pd.Series(port, index=dates, name=name),
        weights=pd.DataFrame(w_rows, index=pd.DatetimeIndex(w_idx), columns=["bond", "equity"]),
        turnover=pd.Series(turn, index=pd.DatetimeIndex(w_idx)),
        info=pd.DataFrame(info, index=pd.DatetimeIndex(w_idx)),
    )


def certainty_equivalent(daily_returns, gamma: float, x0: float = 1.0) -> float:
    r"""CE wealth X0 (mean_d (1 + R_d)^gamma)^{n / gamma} (exp(sum log(1 + R)) at gamma = 0; zero after ruin)."""
    g = 1.0 + np.asarray(daily_returns, dtype=float)
    if np.any(g <= 0):
        return 0.0
    n = len(g)
    if gamma == 0.0:
        return float(x0 * np.exp(np.mean(np.log(g)) * n))
    return float(x0 * np.exp(n / gamma * np.log(np.mean(g ** gamma))))


def performance_metrics(result: BacktestResult, cash_returns: pd.Series, gamma_eval: float = -2.0) -> dict:
    R = result.returns
    rc = cash_returns.reindex(R.index).fillna(0.0)
    ex = R - rc
    years = len(R) / TRADING_DAYS
    X = result.wealth
    terminal = float(X.iloc[-1] / X.iloc[0])
    vol = float(R.std(ddof=1) * np.sqrt(TRADING_DAYS))
    downside = float(np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2)) * np.sqrt(TRADING_DAYS))
    w = result.weights
    return {
        "CAGR": terminal ** (1.0 / years) - 1.0 if terminal > 0 else -1.0,
        "Volatility": vol,
        "Sharpe": float(ex.mean() * TRADING_DAYS / (ex.std(ddof=1) * np.sqrt(TRADING_DAYS))) if ex.std() > 0 else 0.0,
        "Sortino": float(ex.mean() * TRADING_DAYS / downside) if downside > 0 else 0.0,
        "MaxDrawdown": float((X / X.cummax() - 1.0).min()),
        f"CE_wealth(gamma={gamma_eval:g})": certainty_equivalent(R, gamma_eval),
        "TerminalWealth": terminal,
        "AvgTurnover": float(result.turnover.mean()) if len(result.turnover) else 0.0,
        "AvgGrossLeverage": float(w.abs().sum(1).mean()) if len(w) else 0.0,
    }


def static_strategy(weights) -> Callable:
    weights = np.asarray(weights, dtype=float)
    return lambda date, wealth, current: {"weights": weights}
