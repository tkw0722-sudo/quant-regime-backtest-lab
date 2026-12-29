"""Research report generator exporting Markdown, JSON, and CSV equity curves."""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .backtester import BacktestMetrics, run_backtest, run_buy_and_hold
from .strategies import DualMovingAverageStrategy, VolTargetedMomentumStrategy
from .synthetic_market import generate_regime_switching_series
from .walk_forward import WalkForwardSummary, run_walk_forward


def render_study_markdown(
    days: int,
    seed: int,
    cost_bps: float,
    regime_counts: dict[str, int],
    benchmark: BacktestMetrics,
    grid_metrics: list[BacktestMetrics],
    wf: WalkForwardSummary,
    generated_at: str,
) -> str:
    lines = [
        "# Synthetic Regime-Switching Backtest & Walk-Forward Study",
        "",
        "> **100% Synthetic Mathematical Data**: Generated via Markov regime-switching Geometric Brownian Motion. Contains zero real market tickers, zero personal holdings, and zero investment advice.",
        "",
        f"- **Generated (UTC)**: `{generated_at}`",
        f"- **Simulation Length**: `{days}` trading days (`seed={seed}`, `cost={cost_bps} bps`)",
        f"- **Regime Distribution**: "
        + " | ".join(f"{k}: `{v}` days" for k, v in sorted(regime_counts.items())),
        "",
        "## 1. Full-Sample Strategy Sensitivity Grid vs Synthetic Benchmark",
        "",
        "| Strategy | Total Return | Ann. Return | Ann. Vol | Sharpe | Sortino | Max DD | Max DD Days | Calmar | Turnover |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for m in [benchmark, *grid_metrics]:
        lines.append(
            f"| `{m.strategy_name}` | {m.total_return:+.1%} | {m.annualized_return:+.1%} | "
            f"{m.annualized_volatility:.1%} | {m.sharpe_ratio:.2f} | {m.sortino_ratio:.2f} | "
            f"{m.max_drawdown:.1%} | {m.max_drawdown_duration_days}d | {m.calmar_ratio:.2f} | "
            f"{m.total_turnover:.1f} |"
        )

    oos = wf.oos_metrics
    lines.extend(
        [
            "",
            "## 2. Out-of-Sample Walk-Forward Validation",
            "",
            f"- **Stitched OOS Total Return**: `{oos.total_return:+.1%}`",
            f"- **Stitched OOS Sharpe Ratio**: `{oos.sharpe_ratio:.2f}`",
            f"- **Stitched OOS Max Drawdown**: `{oos.max_drawdown:.1%}`",
            f"- **Stitched OOS Max Drawdown Duration**: `{oos.max_drawdown_duration_days}` trading days",
            "",
            "| Fold | Train Days | Test Days | Selected Strategy | Train Sharpe | OOS Return | OOS Sharpe |",
            "| ---: | --- | --- | --- | ---: | ---: | ---: |",
        ]
    )

    for fold in wf.folds:
        lines.append(
            f"| {fold.fold_index} | `{fold.train_start}–{fold.train_end}` | "
            f"`{fold.test_start}–{fold.test_end}` | `{fold.selected_strategy}` | "
            f"{fold.train_sharpe:.2f} | {fold.test_return:+.1%} | {fold.test_sharpe:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Regime-Conditional Performance Attribution",
            "",
            "| Strategy | Regime | Days | Cum. Return | Ann. Return | Ann. Vol | Sharpe | Win Rate |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for m in [benchmark, *grid_metrics, oos]:
        for reg_name, rp in m.regime_breakdown.items():
            lines.append(
                f"| `{m.strategy_name}` | `{reg_name}` | {rp.days} | "
                f"{rp.cumulative_return:+.1%} | {rp.annualized_return:+.1%} | "
                f"{rp.annualized_volatility:.1%} | {rp.sharpe_ratio:.2f} | {rp.win_rate:.1%} |"
            )

    return "\n".join(lines).strip() + "\n"


def run_study(
    days: int = 756,
    seed: int = 42,
    cost_bps: float = 5.0,
    out_dir: Path = Path("outputs"),
) -> dict[str, Any]:
    bars = generate_regime_switching_series(days=days, seed=seed)
    regime_counts = dict(Counter(b.regime for b in bars))

    candidates = [
        DualMovingAverageStrategy(10, 40),
        DualMovingAverageStrategy(20, 60),
        VolTargetedMomentumStrategy(lookback_days=20, vol_window=20, target_annual_vol=0.12),
        VolTargetedMomentumStrategy(lookback_days=40, vol_window=20, target_annual_vol=0.12),
    ]

    benchmark_res = run_buy_and_hold(bars)
    grid_results = [run_backtest(bars, strat, cost_bps=cost_bps) for strat in candidates]
    wf_summary = run_walk_forward(
        bars=bars,
        candidate_strategies=candidates,
        train_window=252,
        test_window=126,
        cost_bps=cost_bps,
    )

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_dir.mkdir(parents=True, exist_ok=True)

    md_path = out_dir / "backtest_study_report.md"
    json_path = out_dir / "backtest_study_metrics.json"
    csv_path = out_dir / "synthetic_equity_curves.csv"

    md_path.write_text(
        render_study_markdown(
            days=days,
            seed=seed,
            cost_bps=cost_bps,
            regime_counts=regime_counts,
            benchmark=benchmark_res.metrics,
            grid_metrics=[r.metrics for r in grid_results],
            wf=wf_summary,
            generated_at=generated_at,
        ),
        encoding="utf-8",
    )

    payload = {
        "generated_at_utc": generated_at,
        "simulation": {"days": days, "seed": seed, "cost_bps": cost_bps, "regimes": regime_counts},
        "benchmark": benchmark_res.metrics.to_dict(),
        "grid": [r.metrics.to_dict() for r in grid_results],
        "walk_forward": wf_summary.to_dict(),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        header = ["day", "synthetic_price", "regime", "benchmark_equity"] + [
            r.metrics.strategy_name for r in grid_results
        ]
        writer.writerow(header)
        for idx, bar in enumerate(bars):
            row = [
                bar.day,
                f"{bar.price:.4f}",
                bar.regime,
                f"{benchmark_res.equity_curve[idx]:.6f}",
            ] + [f"{r.equity_curve[idx]:.6f}" for r in grid_results]
            writer.writerow(row)

    return {
        "markdown_report": str(md_path),
        "json_metrics": str(json_path),
        "equity_csv": str(csv_path),
        "oos_sharpe": wf_summary.oos_metrics.sharpe_ratio,
        "oos_max_drawdown": wf_summary.oos_metrics.max_drawdown,
        "oos_max_drawdown_duration_days": wf_summary.oos_metrics.max_drawdown_duration_days,
        "folds": len(wf_summary.folds),
    }
