"""Unit tests for leak-free causality, transaction costs, and risk metrics."""

import unittest

from quant_regime_lab.backtester import (
    compute_max_drawdown_duration,
    compute_regime_breakdown,
    run_backtest,
)
from quant_regime_lab.strategies import DualMovingAverageStrategy, VolTargetedMomentumStrategy
from quant_regime_lab.synthetic_market import generate_regime_switching_series


class BacktesterTests(unittest.TestCase):
    def test_strict_no_lookahead_causality(self) -> None:
        """Changing future prices after day T must not alter weights/equity up to day T."""
        bars_a = generate_regime_switching_series(days=200, seed=42)
        bars_b = list(bars_a[:100]) + generate_regime_switching_series(
            days=100, seed=999, initial_price=bars_a[99].price
        )

        strat = VolTargetedMomentumStrategy(lookback_days=20, vol_window=20)
        res_a = run_backtest(bars_a, strat, cost_bps=5.0)
        res_b = run_backtest(bars_b, strat, cost_bps=5.0)

        self.assertEqual(res_a.executed_weights[:100], res_b.executed_weights[:100])
        self.assertEqual(res_a.equity_curve[:100], res_b.equity_curve[:100])

    def test_higher_transaction_costs_reduce_terminal_return(self) -> None:
        bars = generate_regime_switching_series(days=400, seed=42)
        strat = DualMovingAverageStrategy(10, 40)
        low_cost = run_backtest(bars, strat, cost_bps=0.0)
        high_cost = run_backtest(bars, strat, cost_bps=25.0)

        self.assertGreater(low_cost.metrics.total_turnover, 0.0)
        self.assertLess(high_cost.metrics.total_return, low_cost.metrics.total_return)
        self.assertLessEqual(high_cost.metrics.max_drawdown, 0.0)

    def test_max_drawdown_duration_edge_cases(self) -> None:
        # Monotonically rising or flat equity curve has zero underwater days.
        self.assertEqual(compute_max_drawdown_duration([1.0, 1.05, 1.10, 1.10, 1.20]), 0)
        self.assertEqual(compute_max_drawdown_duration([]), 0)

        # Underwater for 3 days (indices 2, 3, 4), recovers at index 5.
        self.assertEqual(compute_max_drawdown_duration([1.0, 1.2, 1.1, 1.0, 1.15, 1.2, 1.18]), 3)

        # Longest streak is an unrecovered terminal drawdown of 4 days.
        self.assertEqual(compute_max_drawdown_duration([1.0, 1.1, 1.05, 1.2, 1.1, 1.05, 1.0, 1.08]), 4)

    def test_regime_breakdown_math_and_validation(self) -> None:
        returns = [0.02, 0.01, -0.03, -0.01, 0.005]
        regimes = [
            "TREND_LOW_VOL",
            "TREND_LOW_VOL",
            "STRESS_DRAWDOWN",
            "STRESS_DRAWDOWN",
            "SIDEWAYS_CHOP",
        ]
        breakdown = compute_regime_breakdown(returns, regimes)

        self.assertEqual(
            list(breakdown.keys()),
            ["TREND_LOW_VOL", "SIDEWAYS_CHOP", "STRESS_DRAWDOWN"],
        )
        trend = breakdown["TREND_LOW_VOL"]
        self.assertEqual(trend.days, 2)
        self.assertAlmostEqual(trend.cumulative_return, (1.02 * 1.01) - 1.0, places=6)
        self.assertEqual(trend.win_rate, 1.0)
        self.assertGreater(trend.sharpe_ratio, 0.0)

        stress = breakdown["STRESS_DRAWDOWN"]
        self.assertEqual(stress.days, 2)
        self.assertAlmostEqual(stress.cumulative_return, (0.97 * 0.99) - 1.0, places=6)
        self.assertEqual(stress.win_rate, 0.0)
        self.assertLess(stress.sharpe_ratio, 0.0)

        # Single-observation regime safely reports zero volatility and zero Sharpe.
        chop = breakdown["SIDEWAYS_CHOP"]
        self.assertEqual(chop.days, 1)
        self.assertEqual(chop.annualized_volatility, 0.0)
        self.assertEqual(chop.sharpe_ratio, 0.0)
        self.assertEqual(chop.win_rate, 1.0)

        with self.assertRaises(ValueError):
            compute_regime_breakdown(returns[:3], regimes)

    def test_run_backtest_populates_regime_attribution_and_dd_duration(self) -> None:
        bars = generate_regime_switching_series(days=756, seed=42)
        strat = VolTargetedMomentumStrategy(lookback_days=20, vol_window=20)
        res = run_backtest(bars, strat, cost_bps=5.0)

        self.assertGreaterEqual(res.metrics.max_drawdown_duration_days, 0)
        self.assertLessEqual(res.metrics.max_drawdown_duration_days, res.metrics.days)
        self.assertTrue(res.metrics.regime_breakdown)
        self.assertEqual(
            sum(rp.days for rp in res.metrics.regime_breakdown.values()),
            res.metrics.days,
        )

        payload = res.metrics.to_dict()
        self.assertIn("max_drawdown_duration_days", payload)
        self.assertIn("regime_breakdown", payload)


if __name__ == "__main__":
    unittest.main()
