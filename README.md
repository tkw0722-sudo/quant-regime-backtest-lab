# quant-regime-backtest-lab

**Leak-Free Quantitative Backtesting & Walk-Forward Validation Template on Synthetic Stochastic Regimes**

> **Data & Disclaimer**: All price paths in this repository are **100% mathematically simulated** via a seeded Markov regime-switching Geometric Brownian Motion (GBM) generator. It contains **zero real market tickers, zero personal holdings, zero broker keys, and zero financial/investment advice**.

---

## Why This Project Exists

Quantitative research prototypes frequently fail in production because of subtle methodological bugs—especially **lookahead bias**, **omitted transaction costs**, and **in-sample parameter overfitting**.

Grounded in Applied Physics and computational modeling, `quant-regime-backtest-lab` provides a clean, zero-dependency Python 3.10+ research harness demonstrating:
- **Synthetic Regime-Switching Stochastic Process** (`synthetic_market.py`): Deterministic 3-state Markov chain (`TREND_LOW_VOL`, `SIDEWAYS_CHOP`, `STRESS_DRAWDOWN`) driving Geometric Brownian Motion paths.
- **Causal Signal Strategies** (`strategies.py`):
  - `DualMovingAverageStrategy` (fast/slow SMA crossover)
  - `VolTargetedMomentumStrategy` (trend signal scaled inversely by realized rolling volatility)
- **Strict No-Lookahead Execution Engine** (`backtester.py`): Enforces `w[t-1] * r[t] - turnover * cost_bps` with explicit causality unit tests verifying that modifying future bars cannot alter historical equity or weights.
- **Regime-Conditional Attribution & Drawdown Duration** (`backtester.py`): Breaks down every strategy (including stitched OOS walk-forward results) across `TREND_LOW_VOL`, `SIDEWAYS_CHOP`, and `STRESS_DRAWDOWN` (cumulative return, annualized return, annualized volatility, Sharpe ratio, win rate) and computes longest underwater drawdown duration in trading days.
- **Rolling Walk-Forward Validation** (`walk_forward.py`): Selects candidate strategies strictly on each in-sample training window (`252` days) and stitches strictly out-of-sample test windows (`126` days) with full regime attribution.
- **Automated Research Reporting** (`reporter.py`): Exports Markdown summary tables, JSON risk metrics (`CAGR`, `Volatility`, `Sharpe`, `Sortino`, `Max Drawdown`, `Max DD Days`, `Calmar`, `Turnover`, `Regime Breakdown`), and CSV equity curves.

## Architecture

```mermaid
flowchart LR
    A["Markov Regime-Switching GBM Generator (Seeded)"] --> B["Causal Signal Strategies (DualMA / VolTargetMom)"]
    B --> C["Leak-Free Backtester (w[t-1] * r[t] - tx_cost)"]
    C --> D["Regime Attribution & Drawdown Duration"]
    D --> E["Rolling Walk-Forward Validator (Train -> OOS Stitch)"]
    E --> F["Markdown Report + JSON Metrics + Equity CSV"]
```

## Quick Start (Zero Dependencies, Python 3.10+)

```bash
# Run full synthetic backtest + walk-forward study
PYTHONPATH=src python3 -m quant_regime_lab run --days 756 --seed 42 --cost-bps 5.0 --out-dir outputs

# Run unit tests (including causality, regime attribution, drawdown duration & walk-forward checks)
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Generated artifacts in `outputs/`:
- `outputs/backtest_study_report.md` — Strategy sensitivity grid vs. synthetic benchmark (with `Max DD Days`), fold-by-fold OOS walk-forward table, and regime-conditional attribution table (`TREND_LOW_VOL` vs `SIDEWAYS_CHOP` vs `STRESS_DRAWDOWN`).
- `outputs/backtest_study_metrics.json` — Full structured metrics payload including per-regime statistics and underwater drawdown duration.
- `outputs/synthetic_equity_curves.csv` — Daily synthetic price, regime label, and strategy equity curves.

## Author

Built by **Kelvin Tong (Tong Kai Wing)** — Applied Physics-trained Operations Director & quantitative workflow practitioner (BSc Applied Physics, CityU HK; Research Assistant, Institute of Meteorology and Climatology, University of Hannover, Germany).
