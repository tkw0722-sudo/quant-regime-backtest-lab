"""CLI for running synthetic regime-switching backtest and walk-forward studies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .reporter import run_study


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quant-regime-lab",
        description="Synthetic Markov regime-switching backtest & walk-forward lab.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_cmd = subparsers.add_parser("run", help="Run full synthetic backtest + walk-forward study.")
    run_cmd.add_argument("--days", type=int, default=756, help="Number of synthetic trading days.")
    run_cmd.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    run_cmd.add_argument("--cost-bps", type=float, default=5.0, help="One-way transaction cost in bps.")
    run_cmd.add_argument("--out-dir", type=Path, default=Path("outputs"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        summary = run_study(
            days=args.days,
            seed=args.seed,
            cost_bps=args.cost_bps,
            out_dir=args.out_dir,
        )
        print(json.dumps(summary, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
