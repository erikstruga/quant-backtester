"""Command-line interface for qbt."""

from __future__ import annotations

import argparse
import sys

from qbt.data import load_prices
from qbt.engine import run_backtest
from qbt.metrics import format_summary
from qbt.strategies import REGISTRY


def _add_common_data_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--symbol", default="DEMO", help="Ticker symbol (default: DEMO)")
    p.add_argument("--start", default="2015-01-01", help="Start date YYYY-MM-DD")
    p.add_argument("--end", default=None, help="End date YYYY-MM-DD")
    p.add_argument(
        "--synthetic",
        action="store_true",
        help="Force synthetic data instead of downloading",
    )
    p.add_argument("--capital", type=float, default=10_000.0, help="Initial capital")
    p.add_argument("--cost-bps", type=float, default=1.0, help="Transaction cost (bps)")
    p.add_argument("--slippage-bps", type=float, default=0.0, help="Slippage (bps)")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qbt", description="AI-powered quantitative strategy backtester"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # backtest
    bt = sub.add_parser("backtest", help="Run a built-in strategy")
    _add_common_data_args(bt)
    bt.add_argument(
        "--strategy", default="sma", choices=sorted(REGISTRY), help="Strategy name"
    )
    bt.add_argument("--fast", type=int, help="Fast window (sma/ema)")
    bt.add_argument("--slow", type=int, help="Slow window (sma/ema)")
    bt.add_argument("--period", type=int, help="RSI period")
    bt.add_argument("--lower", type=float, help="RSI lower band")
    bt.add_argument("--upper", type=float, help="RSI upper band")
    bt.add_argument("--window", type=int, help="Bollinger window")
    bt.add_argument("--num-std", type=float, help="Bollinger std multiplier")
    bt.add_argument("--lookback", type=int, help="Momentum lookback")
    bt.add_argument(
        "--explain", action="store_true", help="Have Claude analyze the results"
    )

    # ai-strategy
    ai = sub.add_parser(
        "ai-strategy", help="Generate a strategy from a natural-language description"
    )
    ai.add_argument("description", help="Plain-English strategy description")
    _add_common_data_args(ai)
    ai.add_argument(
        "--explain", action="store_true", help="Also analyze the backtest with Claude"
    )

    # ai-analyze
    an = sub.add_parser("ai-analyze", help="Backtest then analyze with Claude")
    _add_common_data_args(an)
    an.add_argument("--strategy", default="sma", choices=sorted(REGISTRY))

    return parser


def _collect_params(args: argparse.Namespace) -> dict:
    keys = ["fast", "slow", "period", "lower", "upper", "window", "num_std", "lookback"]
    return {k: getattr(args, k) for k in keys if getattr(args, k, None) is not None}


def _run_and_print(args, signals, prices, *, label: str, explain: bool, context: str):
    result = run_backtest(
        prices,
        signals,
        initial_capital=args.capital,
        cost_bps=args.cost_bps,
        slippage_bps=args.slippage_bps,
    )
    print(f"\n{label}")
    print(format_summary(result))

    if explain:
        try:
            from qbt.ai import analyze_results

            print("\nAI analysis")
            print("-" * 32)
            print(analyze_results(result, context=context))
        except Exception as exc:  # noqa: BLE001
            print(f"\n[AI analysis unavailable] {exc}", file=sys.stderr)
    return result


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    prices = load_prices(
        args.symbol, start=args.start, end=args.end, synthetic=args.synthetic
    )
    context = f"{args.symbol} daily, {args.start}..{args.end or 'today'}, {args.cost_bps}bps costs"

    if args.command == "backtest":
        params = _collect_params(args)
        signals = REGISTRY[args.strategy](prices, **params)
        _run_and_print(
            args,
            signals,
            prices,
            label=f"Strategy: {args.strategy} {params or ''}",
            explain=args.explain,
            context=context,
        )

    elif args.command == "ai-strategy":
        try:
            from qbt.ai import generate_strategy
        except Exception as exc:  # noqa: BLE001
            print(f"AI features unavailable: {exc}", file=sys.stderr)
            return 2
        try:
            spec = generate_strategy(args.description)
        except Exception as exc:  # noqa: BLE001
            print(f"Could not generate strategy: {exc}", file=sys.stderr)
            return 2
        print(f"Claude chose: {spec.strategy}  params={spec.params}")
        if spec.rationale:
            print(f"Rationale: {spec.rationale}")
        signals = spec.to_signals(prices)
        _run_and_print(
            args,
            signals,
            prices,
            label=f"AI strategy: {spec.strategy} {spec.params}",
            explain=args.explain,
            context=context,
        )

    elif args.command == "ai-analyze":
        signals = REGISTRY[args.strategy](prices)
        _run_and_print(
            args,
            signals,
            prices,
            label=f"Strategy: {args.strategy}",
            explain=True,
            context=context,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
