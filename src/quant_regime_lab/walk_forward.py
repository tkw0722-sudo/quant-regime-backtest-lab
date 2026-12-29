"""Rolling walk-forward parameter selection to guard against in-sample overfitting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

from .backtester import BacktestMetrics, compute_metrics, run_backtest
from .strategies import SignalStrategy
from .synthetic_market import SyntheticBar


@dataclass(frozen=True)
class WalkForwardFold:
    fold_index: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    selected_strategy: str
    train_sharpe: float
    test_return: float
    test_sharpe: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class WalkForwardSummary:
    folds: list[WalkForwardFold]
    oos_metrics: BacktestMetrics
    oos_equity_curve: list[float]

    def to_dict(self) -> dict:
        return {
            "oos_metrics": self.oos_metrics.to_dict(),
            "folds": [f.to_dict() for f in self.folds],
        }


def run_walk_forward(
    bars: Sequence[SyntheticBar],
    candidate_strategies: Sequence[SignalStrategy],
    train_window: int = 252,
    test_window: int = 126,
    cost_bps: float = 5.0,
) -> WalkForwardSummary:
    """Select best candidate strictly on each train slice, then stitch OOS test returns."""
    if not candidate_strategies:
        raise ValueError("candidate_strategies cannot be empty")
    if len(bars) < train_window + test_window:
        raise ValueError("Series too short for specified train_window + test_window")

    folds: list[WalkForwardFold] = []
    oos_returns: list[float] = []
    oos_regimes: list[str] = []
    oos_equity = [1.0]
    total_turnover = 0.0

    fold_idx = 0
    cursor = 0
    while cursor + train_window + test_window <= len(bars):
        fold_idx += 1
        train_slice = bars[cursor : cursor + train_window]
        test_end = cursor + train_window + test_window
        # Provide warmup context before test_start while computing metrics ONLY on test slice.
        combined_slice = bars[cursor:test_end]

        best_strategy = candidate_strategies[0]
        best_train_sharpe = -1e9
        for strat in candidate_strategies:
            res = run_backtest(train_slice, strat, cost_bps=cost_bps)
            if res.metrics.sharpe_ratio > best_train_sharpe:
                best_train_sharpe = res.metrics.sharpe_ratio
                best_strategy = strat

        # Run selected strategy through combined slice, extract strictly OOS segment.
        full_res = run_backtest(combined_slice, best_strategy, cost_bps=cost_bps)
        fold_oos_rets = full_res.net_daily_returns[train_window:]
        fold_oos_weights = full_res.executed_weights[train_window:]
        fold_oos_regimes = [bar.regime for bar in combined_slice[train_window:]]

        fold_eq = [1.0]
        for r, reg in zip(fold_oos_rets, fold_oos_regimes):
            fold_eq.append(fold_eq[-1] * (1.0 + r))
            oos_equity.append(oos_equity[-1] * (1.0 + r))
            oos_returns.append(r)
            oos_regimes.append(reg)

        fold_turnover = sum(
            abs(fold_oos_weights[i] - fold_oos_weights[i - 1])
            for i in range(1, len(fold_oos_weights))
        )
        total_turnover += fold_turnover

        fold_metrics = compute_metrics(
            strategy_name=best_strategy.name,
            net_daily_returns=fold_oos_rets,
            equity_curve=fold_eq,
            total_turnover=fold_turnover,
            regimes=fold_oos_regimes,
        )

        folds.append(
            WalkForwardFold(
                fold_index=fold_idx,
                train_start=cursor,
                train_end=cursor + train_window - 1,
                test_start=cursor + train_window,
                test_end=test_end - 1,
                selected_strategy=best_strategy.name,
                train_sharpe=best_train_sharpe,
                test_return=fold_metrics.total_return,
                test_sharpe=fold_metrics.sharpe_ratio,
            )
        )
        cursor += test_window

    oos_metrics = compute_metrics(
        strategy_name="WalkForwardOOS",
        net_daily_returns=oos_returns,
        equity_curve=oos_equity,
        total_turnover=total_turnover,
        regimes=oos_regimes,
    )
    return WalkForwardSummary(
        folds=folds,
        oos_metrics=oos_metrics,
        oos_equity_curve=oos_equity,
    )
