"""Unit tests for synthetic Markov regime-switching GBM generator."""

import unittest

from quant_regime_lab.synthetic_market import DEFAULT_REGIMES, generate_regime_switching_series


class SyntheticMarketTests(unittest.TestCase):
    def test_generator_is_deterministic_for_same_seed(self) -> None:
        s1 = generate_regime_switching_series(days=120, seed=7)
        s2 = generate_regime_switching_series(days=120, seed=7)
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 120)
        self.assertTrue(all(bar.price > 0 for bar in s1))
        self.assertTrue(all(bar.regime in DEFAULT_REGIMES for bar in s1))

    def test_different_seeds_produce_distinct_paths(self) -> None:
        s1 = generate_regime_switching_series(days=120, seed=7)
        s2 = generate_regime_switching_series(days=120, seed=8)
        self.assertNotEqual(s1[-1].price, s2[-1].price)


if __name__ == "__main__":
    unittest.main()
