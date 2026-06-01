"""End-to-end example: backtest a handful of strategies and compare them.

Runs fully offline using synthetic data — no API key or network required. Set
ANTHROPIC_API_KEY and pass --explain to add a Claude-written analysis.
"""

from __future__ import annotations

import argparse

from qbt.data import load_prices
from qbt.engine import run_backtest
from qbt.metrics import format_summary, summary
from qbt.strategies import REGISTRY


def main() -> None:
    parser = argparse.ArgumentParser(description="qbt strategy comparison demo")
    parser.add_argument("--symbol", default="DEMO")
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic data")
    parser.add_argument("--explain", action="store_true", help="Add Claude analysis")
    args = parser.parse_args()

    prices = load_prices(args.symbol, start=args.start, synthetic=args.synthetic)
    print(f"Loaded {len(prices)} bars for {args.symbol} "
          f"({prices.index[0].date()} .. {prices.index[-1].date()})\n")

    results = {}
    for name, fn in REGISTRY.items():
        result = run_backtest(prices, fn(prices), cost_bps=2.0)
        results[name] = result
        s = summary(result)
        print(f"{name:<14} "
              f"return={s['total_return']*100:7.2f}%  "
              f"sharpe={s['sharpe']:5.2f}  "
              f"maxDD={s['max_drawdown']*100:7.2f}%  "
              f"trades={s['trades']}")

    best = max(results, key=lambda k: summary(results[k])["sharpe"])
    print(f"\nBest Sharpe: {best}\n")
    print(format_summary(results[best]))

    if args.explain:
        try:
            from qbt.ai import analyze_results

            print("\n" + "=" * 40)
            print(analyze_results(results[best], context=f"{args.symbol} demo"))
        except Exception as exc:  # noqa: BLE001
            print(f"\n[AI analysis skipped] {exc}")


if __name__ == "__main__":
    main()
