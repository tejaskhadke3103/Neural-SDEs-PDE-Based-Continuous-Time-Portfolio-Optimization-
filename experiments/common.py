"""Shared helpers for the experiment scripts: import path, figure style, output folder and calibration."""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Categorical slots, always used in this order (validated colour-blind-safe sequence).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "semibold", "axes.labelsize": 9.5,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.frameon": False, "legend.fontsize": 8.5,
        "lines.linewidth": 2.0, "lines.markersize": 5, "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        "mathtext.fontset": "dejavusans",
    })


apply_style()


def save_figure(fig, name: str) -> Path:
    path = RESULTS / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path.relative_to(ROOT)}")
    return path


def save_table(frame: pd.DataFrame, name: str, index: bool = True) -> Path:
    path = RESULTS / f"{name}.csv"
    frame.to_csv(path, index=index, float_format="%.6g")
    print(f"  saved {path.relative_to(ROOT)}")
    return path


def save_json(obj: dict, name: str) -> Path:
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(obj, indent=2, default=float))
    return path


@contextmanager
def timer(label: str, store: dict | None = None):
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    if store is not None:
        store[label] = elapsed
    print(f"  [{label}] {elapsed:.2f}s")


def source_note(source: str) -> str:
    return "Data: FRED / Yahoo Finance" if source != "synthetic" else "Data: calibrated synthetic fallback (seed 42)"


def standard_calibration(market, kappa_min: float = 0.15) -> dict:
    """Restricted short-rate calibration shared by experiments 1, 2 and 4.

    Over 2005-2024 the 3M T-bill is close to a unit root, so theta is fixed to the sample mean (mean
    targeting) and kappa is floored at ``kappa_min`` (half-life <= ln 2 / kappa_min years).
    """
    from src.data_loader import DT_DAILY
    from src.sde_models.calibration import calibrate_ckls_gmm, calibrate_cir_mle, calibrate_vasicek_mle

    r = market.short_rate.to_numpy()
    theta = float(np.mean(r))
    vas = calibrate_vasicek_mle(r, DT_DAILY, theta=theta, kappa_min=kappa_min)
    cir = calibrate_cir_mle(r, DT_DAILY, theta=theta, kappa_min=kappa_min)
    ckls = calibrate_ckls_gmm(r, DT_DAILY, drift=(vas.params.kappa, vas.params.theta))
    return {"vasicek": vas, "cir": cir, "ckls": ckls, "theta": theta}
