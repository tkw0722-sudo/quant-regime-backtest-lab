"""Leak-free next-bar execution backtester with transaction costs and risk metrics."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

from .strategies import SignalStrategy
from .synthetic_market import TRADING_DAYS_PER_YEAR, SyntheticBar


@dataclass(frozen=True)
class BacktestMetrics:
    strategy_name: str
    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    total_turnover: float
    days: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BacktestResult:
    metrics: BacktestMetrics
    equity_curve: list[float]
    executed_weights: list[float]
    net_daily_returns: list[float]


def compute_metrics(
    strategy_name: str,
    net_daily_returns: Sequence[float],
    equity_curve: Sequence[float],
    total_turnover: float,
) -> BacktestMetrics:
    n = len(net_daily_returns)
    if n < 2:
        raise ValueError("Need at least 2 return observations to compute metrics")

    total_ret = equity_curve[-1] / equity_curve[0] - 1.0
    years = n / TRADING_DAYS_PER_YEAR
    ann_ret = (1.0 + total_ret) ** (1.0 / years) - 1.0 if total_ret > -1.0 else -1.0

    mean_r = sum(net_daily_returns) / n
    var_r = sum((r - mean_r) ** 2 for r in net_daily_returns) / (n - 1)
    ann_vol = math.sqrt(max(var_r, 0.0) * TRADING_DAYS_PER_YEAR)
    sharpe = (mean_r * TRADING_DAYS_PER_YEAR / ann_vol) if ann_vol > 1e-12 else 0.0

    downside = [min(0.0, r) ** 2 for r in net_daily_returns]
    downside_dev = math.sqrt((sum(downside) / n) * TRADING_DAYS_PER_YEAR)
    sortino = (mean_r * TRADING_DAYS_PER_YEAR / downside_dev) if downside_dev > 1e-12 else 0.0

    peak = equity_curve[0]
    max_dd = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = (eq / peak) - 1.0
        if dd < max_dd:
            max_dd = dd

    calmar = (ann_ret / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    return BacktestMetrics(
        strategy_name=strategy_name,
        total_return=round(total_ret, 6),
        annualized_return=round(ann_ret, 6),
        annualized_volatility=round(ann_vol, 6),
        sharpe_ratio=round(sharpe, 4),
        sortino_ratio=round(sortino, 4),
        max_drawdown=round(max_dd, 6),
        calmar_ratio=round(calmar, 4),
        total_turnover=round(total_turnover, 4),
        days=n,
    )


def run_backtest(
    bars: Sequence[SyntheticBar],
    strategy: SignalStrategy,
    cost_bps: float = 5.0,
) -> BacktestResult:
    """Execute strategy using strictly shifted weights w[t-1] on return r[t] (no lookahead)."""
    if len(bars) < 2:
        raise ValueError("Need at least 2 bars to backtest")
    if cost_bps < 0:
        raise ValueError("cost_bps cannot be negative")

    target_weights = strategy.generate_target_weights(bars)
    if len(target_weights) != len(bars):
        raise ValueError("Strategy weights length must match bars length")

    cost_rate = cost_bps / 10_000.0
    equity = 1.0
    equity_curve = [equity]
    executed_weights = [0.0]
    net_returns = [0.0]
    total_turnover = 0.0
    prev_weight = 0.0

    for t in range(1, len(bars)):
        # Signal observed at close of day t-1 is held through day t (strict causality).
        weight = max(0.0, min(1.0, target_weights[t - 1]))
        turnover = abs(weight - prev_weight)
        tx_cost = turnover * cost_rate
        net_ret = (weight * bars[t].daily_return) - tx_cost
        equity *= 1.0 + net_ret

        total_turnover += turnover
        prev_weight = weight
        executed_weights.append(weight)
        net_returns.append(net_ret)
        equity_curve.append(equity)

    metrics = compute_metrics(
        strategy_name=strategy.name,
        net_daily_returns=net_returns[1:],
        equity_curve=equity_curve,
        total_turnover=total_turnover,
    )
    return BacktestResult(
        metrics=metrics,
        equity_curve=equity_curve,
        executed_weights=executed_weights,
        net_daily_returns=net_returns,
    )


def run_buy_and_hold(bars: Sequence[SyntheticBar]) -> BacktestResult:
    """Simple 100% synthetic benchmark for baseline comparison."""

    class _BuyAndHold:
        name = "SyntheticBuyAndHold"

        def generate_target_weights(self, series: Sequence[SyntheticBar]) -> list[float]:
            return [1.0] * len(series)

    return run_backtest(bars, _BuyAndHold(), cost_bps=0.0)
