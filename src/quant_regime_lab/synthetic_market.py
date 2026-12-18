"""Synthetic Markov regime-switching Geometric Brownian Motion (GBM) generator.

Produces 100% artificial stochastic price paths for research & backtest validation.
No real market tickers, exchange feeds, or personal holdings are used.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class RegimeParams:
    name: str
    annual_drift: float
    annual_volatility: float


@dataclass(frozen=True)
class SyntheticBar:
    day: int
    price: float
    daily_return: float
    regime: str


DEFAULT_REGIMES: dict[str, RegimeParams] = {
    "TREND_LOW_VOL": RegimeParams("TREND_LOW_VOL", annual_drift=0.14, annual_volatility=0.12),
    "SIDEWAYS_CHOP": RegimeParams("SIDEWAYS_CHOP", annual_drift=0.01, annual_volatility=0.18),
    "STRESS_DRAWDOWN": RegimeParams("STRESS_DRAWDOWN", annual_drift=-0.22, annual_volatility=0.34),
}

# Persistent Markov transition matrix across the three synthetic volatility regimes.
TRANSITION_MATRIX: dict[str, tuple[tuple[str, float], ...]] = {
    "TREND_LOW_VOL": (("TREND_LOW_VOL", 0.975), ("SIDEWAYS_CHOP", 0.020), ("STRESS_DRAWDOWN", 0.005)),
    "SIDEWAYS_CHOP": (("TREND_LOW_VOL", 0.025), ("SIDEWAYS_CHOP", 0.955), ("STRESS_DRAWDOWN", 0.020)),
    "STRESS_DRAWDOWN": (("TREND_LOW_VOL", 0.015), ("SIDEWAYS_CHOP", 0.045), ("STRESS_DRAWDOWN", 0.940)),
}


def _next_regime(current: str, rng: random.Random) -> str:
    draw = rng.random()
    cumulative = 0.0
    for target, prob in TRANSITION_MATRIX[current]:
        cumulative += prob
        if draw <= cumulative:
            return target
    return current


def generate_regime_switching_series(
    days: int = 756,
    seed: int = 42,
    initial_price: float = 100.0,
) -> list[SyntheticBar]:
    """Generate a reproducible synthetic price series with Markov volatility regimes."""
    if days < 2:
        raise ValueError("days must be at least 2")
    if initial_price <= 0:
        raise ValueError("initial_price must be positive")

    rng = random.Random(seed)
    dt = 1.0 / TRADING_DAYS_PER_YEAR
    sqrt_dt = math.sqrt(dt)

    regime = "TREND_LOW_VOL"
    price = initial_price
    bars = [SyntheticBar(day=0, price=round(price, 6), daily_return=0.0, regime=regime)]

    for day in range(1, days):
        regime = _next_regime(regime, rng)
        params = DEFAULT_REGIMES[regime]
        z = rng.gauss(0.0, 1.0)
        log_ret = (
            (params.annual_drift - 0.5 * params.annual_volatility ** 2) * dt
            + params.annual_volatility * sqrt_dt * z
        )
        next_price = price * math.exp(log_ret)
        simple_ret = (next_price / price) - 1.0
        price = next_price
        bars.append(
            SyntheticBar(
                day=day,
                price=round(price, 6),
                daily_return=simple_ret,
                regime=regime,
            )
        )

    return bars
