"""Three-asset portfolio control: mean-variance stages, HJB solvers (FDM, PINN) and the backtester."""
from .backtest import BacktestResult, build_asset_returns, certainty_equivalent, performance_metrics, run_backtest
from .hjb_fdm import FDMResult, explicit_stability_limit, solve_hjb_fdm
from .hjb_pinn import DNSHJB, HJBPINN, PINNConfig, PsiNet, ShortRateHJB
from .market import (ThreeAssetMarket, constrained_affine_vasicek, korn_kraft_g, korn_kraft_policy, korn_kraft_psi,
                     policy_from_gradient, solve_box_qp)
from .mean_variance import (DualMomentForecaster, ZhouLiLQ, frontier_variance, markowitz_closed_form,
                            markowitz_weights)
