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
- **Rolling Walk-Forward Validation** (`walk_forward.py`): Selects candidate strategies strictly on each in-sample training window (`252` days) and stitches strictly out-of-sample test windows (`126` days).
- **Automated Research Reporting** (`reporter.py`): Exports Markdown summary tables, JSON risk metrics (`CAGR`, `Volatility`, `Sharpe`, `Sortino`, `Max Drawdown`, `Calmar`, `Turnover`), and CSV equity curves.

## Architecture

```mermaid
flowchart LR
    A["Markov Regime-Switching GBM Generator (Seeded)"] --> B["Causal Signal Strategies (DualMA / VolTargetMom)"]
    B --> C["Leak-Free Backtester (w[t-1] * r[t] - tx_cost)"]
    C --> D["Rolling Walk-Forward Validator (Train -> OOS Stitch)"]
    D --> E["Markdown Report + JSON Metrics + Equity CSV"]
```

## Quick Start (Zero Dependencies, Python 3.10+)

```bash
# Run full synthetic backtest + walk-forward study
PYTHONPATH=src python3 -m quant_regime_lab run --days 756 --seed 42 --cost-bps 5.0 --out-dir outputs

# Run unit tests (including causality & walk-forward checks)
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Generated artifacts in `outputs/`:
- `outputs/backtest_study_report.md` — Strategy sensitivity grid vs. synthetic benchmark + fold-by-fold OOS walk-forward table.
- `outputs/backtest_study_metrics.json` — Full structured metrics payload.
- `outputs/synthetic_equity_curves.csv` — Daily synthetic price, regime label, and strategy equity curves.

## Author

Built by **Kelvin Tong (Tong Kai Wing)** — Applied Physics-trained Commercial & Operations Manager (CityU HK; Exchange & Computational Research, University of Hannover, Germany).
