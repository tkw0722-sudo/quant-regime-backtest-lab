"""Unit tests for leak-free causality, transaction costs, and risk metrics."""

import unittest

from quant_regime_lab.backtester import run_backtest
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


if __name__ == "__main__":
    unittest.main()
