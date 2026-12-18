"""Unit tests for rolling walk-forward validation and report export."""

import tempfile
import unittest
from pathlib import Path

from quant_regime_lab.reporter import run_study
from quant_regime_lab.strategies import DualMovingAverageStrategy, VolTargetedMomentumStrategy
from quant_regime_lab.synthetic_market import generate_regime_switching_series
from quant_regime_lab.walk_forward import run_walk_forward


class WalkForwardTests(unittest.TestCase):
    def test_walk_forward_produces_non_overlapping_oos_folds(self) -> None:
        bars = generate_regime_switching_series(days=756, seed=42)
        candidates = [
            DualMovingAverageStrategy(10, 40),
            VolTargetedMomentumStrategy(lookback_days=20, vol_window=20),
        ]
        wf = run_walk_forward(bars, candidates, train_window=252, test_window=126)

        self.assertEqual(len(wf.folds), 4)
        for idx in range(1, len(wf.folds)):
            self.assertEqual(wf.folds[idx].test_start, wf.folds[idx - 1].test_end + 1)
        self.assertEqual(len(wf.oos_equity_curve), 4 * 126 + 1)

    def test_run_study_exports_markdown_json_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            summary = run_study(days=600, seed=42, cost_bps=5.0, out_dir=Path(tmpdir))
            self.assertTrue(Path(summary["markdown_report"]).exists())
            self.assertTrue(Path(summary["json_metrics"]).exists())
            self.assertTrue(Path(summary["equity_csv"]).exists())


if __name__ == "__main__":
    unittest.main()
