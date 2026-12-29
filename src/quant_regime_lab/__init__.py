"""Quantitative backtesting & walk-forward template on synthetic stochastic series."""

from .backtester import (
    BacktestMetrics,
    BacktestResult,
    RegimePerformance,
    compute_max_drawdown_duration,
    compute_regime_breakdown,
    run_backtest,
)
from .reporter import run_study
from .strategies import (
    DualMovingAverageStrategy,
    VolTargetedMomentumStrategy,
)
from .synthetic_market import SyntheticBar, generate_regime_switching_series
from .walk_forward import WalkForwardFold, WalkForwardSummary, run_walk_forward

__all__ = [
    "BacktestMetrics",
    "BacktestResult",
    "DualMovingAverageStrategy",
    "RegimePerformance",
    "SyntheticBar",
    "VolTargetedMomentumStrategy",
    "WalkForwardFold",
    "WalkForwardSummary",
    "compute_max_drawdown_duration",
    "compute_regime_breakdown",
    "generate_regime_switching_series",
    "run_backtest",
    "run_study",
    "run_walk_forward",
]
