"""Causal, leak-free quantitative trading signal strategies."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence

from .synthetic_market import TRADING_DAYS_PER_YEAR, SyntheticBar


class SignalStrategy(Protocol):
    name: str

    def generate_target_weights(self, bars: Sequence[SyntheticBar]) -> list[float]:
        """Return target position weight in [0.0, 1.0] computed strictly from bars[0..t]."""
        ...


@dataclass(frozen=True)
class DualMovingAverageStrategy:
    """Long-only fast/slow moving average crossover strategy."""

    fast_window: int = 15
    slow_window: int = 50

    def __post_init__(self) -> None:
        if self.fast_window < 2 or self.slow_window <= self.fast_window:
            raise ValueError("Require 2 <= fast_window < slow_window")

    @property
    def name(self) -> str:
        return f"DualMA({self.fast_window},{self.slow_window})"

    def generate_target_weights(self, bars: Sequence[SyntheticBar]) -> list[float]:
        prices = [b.price for b in bars]
        weights: list[float] = []
        for idx in range(len(prices)):
            if idx + 1 < self.slow_window:
                weights.append(0.0)
                continue
            fast_avg = sum(prices[idx + 1 - self.fast_window : idx + 1]) / self.fast_window
            slow_avg = sum(prices[idx + 1 - self.slow_window : idx + 1]) / self.slow_window
            weights.append(1.0 if fast_avg > slow_avg else 0.0)
        return weights


@dataclass(frozen=True)
class VolTargetedMomentumStrategy:
    """Trend signal scaled inversely by realized rolling volatility (risk parity style)."""

    lookback_days: int = 30
    vol_window: int = 20
    target_annual_vol: float = 0.12
    max_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.lookback_days < 5 or self.vol_window < 5:
            raise ValueError("lookback_days and vol_window must be >= 5")
        if self.target_annual_vol <= 0 or self.max_weight <= 0:
            raise ValueError("target_annual_vol and max_weight must be positive")

    @property
    def name(self) -> str:
        return f"VolTargetMom(lb={self.lookback_days},vol={self.vol_window})"

    def generate_target_weights(self, bars: Sequence[SyntheticBar]) -> list[float]:
        weights: list[float] = []
        warmup = max(self.lookback_days, self.vol_window)
        for idx in range(len(bars)):
            if idx < warmup:
                weights.append(0.0)
                continue
            momentum = (bars[idx].price / bars[idx - self.lookback_days].price) - 1.0
            if momentum <= 0.0:
                weights.append(0.0)
                continue

            recent_rets = [bars[j].daily_return for j in range(idx - self.vol_window + 1, idx + 1)]
            mean_r = sum(recent_rets) / len(recent_rets)
            variance = sum((r - mean_r) ** 2 for r in recent_rets) / max(1, len(recent_rets) - 1)
            ann_vol = math.sqrt(max(variance, 1e-12) * TRADING_DAYS_PER_YEAR)
            raw_weight = self.target_annual_vol / ann_vol
            weights.append(round(min(self.max_weight, max(0.0, raw_weight)), 4))
        return weights
