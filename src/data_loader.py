"""Market data pipeline: U.S. Treasury constant-maturity yields and the S&P 500.

Real data
---------
* Treasury yields (3M, 1Y, 2Y, 5Y, 10Y, 30Y) come from the public FRED CSV
  endpoint (series ``DGS3MO, DGS1, DGS2, DGS5, DGS10, DGS30``).
* The S&P 500 index (``^GSPC``) comes from Yahoo Finance through ``yfinance``.
  The FRED ``SP500`` series is a second source if Yahoo is unavailable.

Both are cached as CSV files under ``data/`` after the first successful
download. Run ``python -m src.data_loader --download`` once with internet
access to build the cache.

Synthetic fallback
------------------
When the cache is missing and the download fails (offline machine, API change,
rate limit), the loader builds a deterministic synthetic data set (``seed=42``)
over the same 2005-2024 calendar. The yield curve is a Dynamic Nelson-Siegel
curve whose factors pass through anchor points read off the historical 3M, 10Y
and 30Y yields (zero-lower-bound years, the 2022-23 hiking cycle and so on),
plus mean-reverting noise. The equity index is a GARCH(1,1) Student-t return
process tied by a Brownian bridge to historical S&P 500 levels, so it has
heavy tails, volatility clustering and the 2008 and 2020 crashes. Every test
uses the synthetic data, so the test suite never needs the network.

Set the environment variable ``NSPH_OFFLINE=1`` to skip any download attempt, or
``NSPH_DATA_SOURCE=synthetic`` to force the synthetic data even when a cache exists.
"""
from __future__ import annotations

import argparse
import io
import os
import time
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.sde_models.yield_curve import NS_LAMBDA, nelson_siegel_loadings

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

START_DATE = "2005-01-01"
END_DATE = "2024-04-30"

TREASURY_SERIES = {
    "3M": "DGS3MO",
    "1Y": "DGS1",
    "2Y": "DGS2",
    "5Y": "DGS5",
    "10Y": "DGS10",
    "30Y": "DGS30",
}
MATURITIES_YEARS = np.array([0.25, 1.0, 2.0, 5.0, 10.0, 30.0])
MATURITIES_MONTHS = 12.0 * MATURITIES_YEARS
TRADING_DAYS = 252
DT_DAILY = 1.0 / TRADING_DAYS

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start}&coed={end}"
TREASURY_CACHE = DATA_DIR / "treasury_yields_fred.csv"
SP500_CACHE = DATA_DIR / "sp500_close.csv"
OFFLINE_ENV = "NSPH_OFFLINE"
SOURCE_ENV = "NSPH_DATA_SOURCE"


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------
def _offline() -> bool:
    return os.environ.get(OFFLINE_ENV, "0").strip().lower() in {"1", "true", "yes"}


def _fetch_text(url: str, timeout: float = 60.0, retries: int = 3) -> str:
    """GET ``url`` as text, retrying on transient network errors (FRED can take ~10 s per series)."""
    # Plain urllib User-Agent: FRED's bot filter stalls some browser-like agent strings.
    request = urllib.request.Request(url)
    last_error = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read().decode("utf-8")
        except OSError as exc:  # URLError, TimeoutError and socket errors all derive from OSError
            last_error = exc
            time.sleep(2.0 * (attempt + 1))
    raise last_error


def download_fred_series(series_id: str, start: str = START_DATE, end: str = END_DATE,
                         timeout: float = 60.0) -> pd.Series:
    """Download one FRED series as a float Series indexed by date (missing values dropped)."""
    text = _fetch_text(FRED_URL.format(sid=series_id, start=start, end=end), timeout=timeout)
    frame = pd.read_csv(io.StringIO(text))
    date_col = frame.columns[0]  # 'DATE' (old endpoint) or 'observation_date' (new endpoint)
    frame[date_col] = pd.to_datetime(frame[date_col])
    values = pd.to_numeric(frame[series_id], errors="coerce")  # FRED encodes missing as '.'
    series = pd.Series(values.to_numpy(), index=pd.DatetimeIndex(frame[date_col], name="date"), name=series_id)
    series = series.loc[(series.index >= pd.Timestamp(start)) & (series.index <= pd.Timestamp(end))]
    return series.dropna()


def download_treasury_yields(start: str = START_DATE, end: str = END_DATE, timeout: float = 60.0) -> pd.DataFrame:
    """Treasury constant-maturity yields in percent, one column per maturity."""
    columns = {label: download_fred_series(sid, start, end, timeout) for label, sid in TREASURY_SERIES.items()}
    frame = pd.DataFrame(columns).dropna(how="any")
    frame.index.name = "date"
    return frame


def download_sp500(start: str = START_DATE, end: str = END_DATE, timeout: float = 60.0) -> pd.DataFrame:
    """S&P 500 daily close from Yahoo Finance, with FRED ``SP500`` as a second source."""
    try:
        import yfinance as yf

        end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        raw = yf.download("^GSPC", start=start, end=end_exclusive, auto_adjust=False,
                          progress=False, timeout=timeout)
        if raw is None or len(raw) == 0:
            raise RuntimeError("yfinance returned no rows")
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):  # newer yfinance returns MultiIndex columns
            close = close.iloc[:, 0]
        frame = pd.DataFrame({"close": close.astype(float).to_numpy()},
                             index=pd.DatetimeIndex(pd.to_datetime(close.index).tz_localize(None), name="date"))
        return frame.dropna()
    except Exception as exc:  # pragma: no cover - depends on the network
        warnings.warn(f"Yahoo Finance download failed ({exc}); trying FRED SP500.", RuntimeWarning)
        series = download_fred_series("SP500", start, end, timeout)
        return pd.DataFrame({"close": series.to_numpy()}, index=pd.DatetimeIndex(series.index, name="date"))


# ---------------------------------------------------------------------------
# Synthetic data (deterministic, seed=42)
# ---------------------------------------------------------------------------
# (date, 3M %, 10Y %, 30Y %) read off the historical constant-maturity curves.
_YIELD_ANCHORS = [
    ("2005-01-03", 2.30, 4.25, 4.85), ("2006-07-03", 5.05, 5.10, 5.15), ("2007-07-02", 4.95, 5.00, 5.10),
    ("2008-01-15", 3.10, 3.70, 4.30), ("2008-12-19", 0.05, 2.25, 2.70), ("2009-06-10", 0.18, 3.90, 4.70),
    ("2010-10-01", 0.13, 2.50, 3.70), ("2011-04-01", 0.08, 3.45, 4.50), ("2012-07-25", 0.10, 1.45, 2.50),
    ("2013-12-31", 0.07, 3.00, 3.95), ("2015-12-16", 0.26, 2.27, 3.00), ("2016-07-08", 0.30, 1.37, 2.11),
    ("2017-12-29", 1.39, 2.40, 2.74), ("2018-11-08", 2.35, 3.24, 3.40), ("2019-08-28", 1.99, 1.47, 1.95),
    ("2020-01-02", 1.54, 1.88, 2.33), ("2020-04-09", 0.12, 0.72, 1.30), ("2020-08-04", 0.10, 0.52, 1.19),
    ("2021-03-19", 0.02, 1.73, 2.45), ("2021-12-31", 0.06, 1.52, 1.90), ("2022-06-14", 1.65, 3.48, 3.45),
    ("2022-10-24", 4.10, 4.24, 4.35), ("2023-03-08", 5.05, 3.98, 3.90), ("2023-10-19", 5.60, 4.98, 5.10),
    ("2023-12-27", 5.40, 3.79, 3.95), ("2024-04-30", 5.45, 4.68, 4.79),
]

# (date, S&P 500 close) at the main turning points.
_SPX_ANCHORS = [
    ("2005-01-03", 1202.1), ("2005-12-30", 1248.3), ("2007-10-09", 1565.2), ("2008-09-02", 1277.6),
    ("2008-11-20", 752.4), ("2009-03-09", 676.5), ("2010-04-23", 1217.3), ("2010-07-02", 1022.6),
    ("2011-04-29", 1363.6), ("2011-10-03", 1099.2), ("2012-12-31", 1426.2), ("2013-12-31", 1848.4),
    ("2015-05-21", 2130.8), ("2016-02-11", 1829.1), ("2017-12-29", 2673.6), ("2018-09-20", 2930.8),
    ("2018-12-24", 2351.1), ("2020-02-19", 3386.2), ("2020-03-23", 2237.4), ("2020-12-31", 3756.1),
    ("2022-01-03", 4796.6), ("2022-10-12", 3577.0), ("2023-07-31", 4588.9), ("2023-10-27", 4117.4),
    ("2023-12-29", 4769.8), ("2024-03-28", 5254.4), ("2024-04-19", 4967.2), ("2024-04-30", 5035.7),
]

# (date, annualised equity volatility) regime anchors.
_VOL_ANCHORS = [
    ("2005-01-03", 0.10), ("2007-02-01", 0.10), ("2007-08-15", 0.20), ("2008-09-01", 0.28),
    ("2008-11-01", 0.75), ("2009-06-01", 0.28), ("2010-05-20", 0.32), ("2011-01-01", 0.15),
    ("2011-08-15", 0.40), ("2012-06-01", 0.16), ("2014-06-01", 0.10), ("2015-08-25", 0.25),
    ("2017-06-01", 0.07), ("2018-02-08", 0.28), ("2018-12-24", 0.30), ("2019-06-01", 0.13),
    ("2020-01-15", 0.12), ("2020-03-16", 0.85), ("2020-06-15", 0.32), ("2021-06-01", 0.12),
    ("2022-03-01", 0.27), ("2022-10-01", 0.26), ("2023-06-01", 0.13), ("2024-04-30", 0.12),
]


def _anchor_interp(index: pd.DatetimeIndex, anchors: list, column: int) -> np.ndarray:
    x = index.asi8.astype(float)
    xp = pd.to_datetime([a[0] for a in anchors]).asi8.astype(float)
    fp = np.array([a[column] for a in anchors], dtype=float)
    return np.interp(x, xp, fp)


def _softplus(x: np.ndarray, sharpness: float) -> np.ndarray:
    return np.logaddexp(0.0, sharpness * x) / sharpness


def synthetic_treasury_yields(seed: int = 42, start: str = START_DATE, end: str = END_DATE) -> pd.DataFrame:
    """Synthetic Treasury yields in percent on business days between ``start`` and ``end``."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range(start, end, name="date")
    n = len(index)

    # Solve the 3x3 Nelson-Siegel system at each anchor so the factor path reproduces the 3M/10Y/30Y anchors.
    anchor_load = nelson_siegel_loadings(np.array([3.0, 120.0, 360.0]))
    anchor_factors = []
    for date, y3m, y10, y30 in _YIELD_ANCHORS:
        level, slope, curvature = np.linalg.solve(anchor_load, np.array([y3m, y10, y30]))
        anchor_factors.append((date, level, slope, curvature))
    base = np.column_stack([_anchor_interp(index, anchor_factors, j) for j in (1, 2, 3)])

    # Stationary OU deviations around the anchor path (daily vol in percentage points, 40-day half-life).
    # Shock size grows with the short-rate level (CKLS-type elasticity): at the zero lower bound
    # T-bill yields barely move, while in 2006-07 and 2023 they move several basis points a day.
    kappa = np.log(2.0) / 40.0
    daily_vol = np.array([0.045, 0.055, 0.09])
    phi = np.exp(-kappa)
    innov_sd = daily_vol * np.sqrt((1.0 - phi ** 2) / (2.0 * kappa))
    short_base = base @ nelson_siegel_loadings(np.array([3.0]))[0]
    level_scale = np.clip((np.maximum(short_base, 0.0) + 0.25) / 3.0, 0.08, 1.6) ** 0.6
    dev = np.zeros((n, 3))
    for t in range(1, n):
        dev[t] = phi * dev[t - 1] + level_scale[t] * innov_sd * rng.standard_normal(3)
    factors = base + dev

    yields = factors @ nelson_siegel_loadings(MATURITIES_MONTHS).T
    yields += 0.01 * level_scale[:, None] * rng.standard_normal(yields.shape)  # ~1 bp measurement noise
    yields = np.maximum(_softplus(yields, sharpness=15.0), 0.01)  # smooth zero lower bound, 1 bp floor
    frame = pd.DataFrame(np.round(yields, 4), index=index, columns=list(TREASURY_SERIES))
    return frame


def synthetic_sp500(seed: int = 42, start: str = START_DATE, end: str = END_DATE) -> pd.DataFrame:
    """Synthetic S&P 500 closes: GARCH(1,1) Student-t returns tied to historical levels."""
    rng = np.random.default_rng(seed + 1)
    index = pd.bdate_range(start, end, name="date")
    n = len(index)
    nu = 4.0
    z = rng.standard_t(nu, size=n) / np.sqrt(nu / (nu - 2.0))
    omega, alpha, beta = 0.05, 0.08, 0.87  # unit-mean GARCH multiplier
    h = np.ones(n)
    for t in range(1, n):
        h[t] = omega + alpha * h[t - 1] * z[t - 1] ** 2 + beta * h[t - 1]
    vol = _anchor_interp(index, _VOL_ANCHORS, 1) / np.sqrt(TRADING_DAYS)
    shocks = vol * np.sqrt(h) * z
    shocks[0] = 0.0
    walk = np.cumsum(shocks)

    # Brownian bridge: the log price passes through every historical anchor exactly.
    anchor_dates = pd.to_datetime([a[0] for a in _SPX_ANCHORS])
    anchor_pos = np.clip(index.searchsorted(anchor_dates), 0, n - 1)
    pos = np.arange(n, dtype=float)
    walk_at_anchor = np.interp(pos, anchor_pos.astype(float), walk[anchor_pos])
    log_anchor = np.interp(pos, anchor_pos.astype(float), np.log([a[1] for a in _SPX_ANCHORS]))
    log_close = log_anchor + walk - walk_at_anchor
    return pd.DataFrame({"close": np.round(np.exp(log_close), 2)}, index=index)


# ---------------------------------------------------------------------------
# Public loaders
# ---------------------------------------------------------------------------
def _read_cache(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0, parse_dates=True)


def load_treasury_yields(source: str = "auto", as_decimal: bool = True, refresh: bool = False) -> pd.DataFrame:
    """Treasury yields with columns 3M..30Y.

    ``source`` is ``"auto"`` (cache, then download, then synthetic), ``"real"``
    (cache or download, raise on failure) or ``"synthetic"``. The data source is
    stored in ``frame.attrs["source"]``.
    """
    frame, label = None, "synthetic"
    if source not in {"auto", "real", "synthetic"}:
        raise ValueError(f"unknown source {source!r}")
    if source != "synthetic":
        if TREASURY_CACHE.exists() and not refresh:
            frame, label = _read_cache(TREASURY_CACHE), "fred"
        elif not _offline() or source == "real":
            try:
                frame = download_treasury_yields()
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                frame.to_csv(TREASURY_CACHE)
                label = "fred"
            except Exception as exc:
                if source == "real":
                    raise
                warnings.warn(f"FRED download failed ({exc}); using synthetic yields (seed=42).", RuntimeWarning)
    if frame is None:
        frame = synthetic_treasury_yields()
    frame = frame[list(TREASURY_SERIES)].astype(float)
    if as_decimal:
        frame = frame / 100.0
    frame.attrs["source"] = label
    return frame


def load_sp500(source: str = "auto", refresh: bool = False) -> pd.DataFrame:
    """S&P 500 daily close (column ``close``); ``frame.attrs["source"]`` records the origin."""
    frame, label = None, "synthetic"
    if source not in {"auto", "real", "synthetic"}:
        raise ValueError(f"unknown source {source!r}")
    if source != "synthetic":
        if SP500_CACHE.exists() and not refresh:
            frame, label = _read_cache(SP500_CACHE), "yahoo"
        elif not _offline() or source == "real":
            try:
                frame = download_sp500()
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                frame.to_csv(SP500_CACHE)
                label = "yahoo"
            except Exception as exc:
                if source == "real":
                    raise
                warnings.warn(f"S&P 500 download failed ({exc}); using synthetic prices (seed=42).", RuntimeWarning)
    if frame is None:
        frame = synthetic_sp500()
    frame = frame[["close"]].astype(float)
    frame.attrs["source"] = label
    return frame


@dataclass
class MarketData:
    """Yields (decimal) and S&P 500 closes aligned on common trading days."""

    yields: pd.DataFrame
    sp500: pd.DataFrame
    source: str

    @property
    def short_rate(self) -> pd.Series:
        """3-month T-bill yield used as the short-rate proxy r_t (decimal)."""
        return self.yields["3M"]

    @property
    def log_returns(self) -> pd.Series:
        return np.log(self.sp500["close"]).diff().dropna()


def load_market_data(source: str | None = None) -> MarketData:
    """Aligned yields and S&P 500 closes.

    ``source`` defaults to the ``NSPH_DATA_SOURCE`` environment variable (``auto`` when unset), so
    ``NSPH_DATA_SOURCE=synthetic python experiments/run_all.py`` reproduces every experiment offline.
    """
    if source is None:
        source = os.environ.get(SOURCE_ENV, "auto").strip().lower() or "auto"
    yields = load_treasury_yields(source=source)
    sp500 = load_sp500(source=source)
    common = yields.index.intersection(sp500.index)
    label = yields.attrs["source"] if yields.attrs["source"] == "synthetic" else (
        f"{yields.attrs['source']}+{sp500.attrs['source']}")
    if sp500.attrs["source"] == "synthetic":
        label = "synthetic" if yields.attrs["source"] == "synthetic" else f"{yields.attrs['source']}+synthetic"
    return MarketData(yields=yields.loc[common], sp500=sp500.loc[common], source=label)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Download or inspect the market data cache.")
    parser.add_argument("--download", action="store_true", help="download FRED and Yahoo data into data/")
    args = parser.parse_args()
    if args.download:
        yields = load_treasury_yields(source="real", as_decimal=False, refresh=True)
        print(f"Treasury yields: {len(yields)} rows {yields.index[0].date()} .. {yields.index[-1].date()} -> {TREASURY_CACHE}")
        spx = load_sp500(source="real", refresh=True)
        print(f"S&P 500:         {len(spx)} rows {spx.index[0].date()} .. {spx.index[-1].date()} -> {SP500_CACHE}")
    data = load_market_data()
    print(f"Active data source: {data.source}; {len(data.yields)} aligned trading days.")
    print(data.yields.describe().T[["mean", "std", "min", "max"]].round(4))


if __name__ == "__main__":
    _main()
