# qbt — AI-Powered Quantitative Strategy Backtester

A clean, vectorized backtesting engine for systematic trading strategies, with
**AI superpowers** powered by Claude:

- 🧠 **Natural-language strategy generation** — describe a strategy in plain English
  (`"go long when RSI is oversold and price is above the 200-day average"`) and get a
  runnable, parameterized strategy back.
- 📊 **AI result analysis** — feed your backtest metrics to Claude and get a sharp,
  quant-grade critique: what's driving returns, overfitting red flags, and what to try next.

Everything is deterministic and offline-friendly: the engine, data layer, and tests run
**without any API key**. The AI features kick in when you set `ANTHROPIC_API_KEY`.

---

## Features

- **Vectorized engine** with realistic transaction costs, slippage, and no look-ahead bias
  (signals execute on the *next* bar).
- **Built-in strategies**: buy & hold, SMA/EMA crossover, RSI mean-reversion,
  Bollinger Bands, time-series momentum.
- **Performance metrics**: total return, CAGR, annualized volatility, Sharpe, Sortino,
  max drawdown, Calmar, win rate, and trade count.
- **Pluggable data**: live data via `yfinance`, or a built-in synthetic
  geometric-Brownian-motion generator so everything works offline.
- **CLI + Python API**: backtest, generate strategies from prompts, and analyze results
  from the terminal.
- **Tested & CI-ready**: pytest suite + GitHub Actions workflow.

---

## Install

```bash
git clone https://github.com/<you>/quant-backtester.git
cd quant-backtester
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

For live market data and AI features:

```bash
pip install -e ".[full]"
cp .env.example .env        # then add your ANTHROPIC_API_KEY
```

---

## Quickstart

### CLI

```bash
# Backtest an SMA crossover on synthetic data (no network/keys needed)
qbt backtest --symbol DEMO --strategy sma --fast 20 --slow 50

# Use real data from Yahoo Finance
qbt backtest --symbol AAPL --start 2018-01-01 --strategy rsi

# Let Claude design a strategy from a description, then backtest it
qbt ai-strategy "buy when the 50-day crosses above the 200-day, exit on the reverse cross" \
  --symbol SPY --start 2010-01-01

# Backtest, then have Claude analyze the results
qbt backtest --symbol AAPL --strategy bollinger --explain
```

### Python

```python
from qbt.data import load_prices
from qbt.strategies import sma_crossover
from qbt.engine import run_backtest
from qbt.metrics import summary

prices = load_prices("AAPL", start="2018-01-01")     # falls back to synthetic if offline
signals = sma_crossover(prices, fast=20, slow=50)
result = run_backtest(prices, signals, cost_bps=2.0)

print(summary(result))                                # dict of performance metrics
result.equity.plot()                                  # equity curve (pandas)
```

### AI features

```python
from qbt.ai import generate_strategy, analyze_results

# Natural language -> structured strategy spec -> signals
spec = generate_strategy("mean-revert on RSI below 30, exit above 55")
signals = spec.to_signals(prices)

# Quant-grade analysis of a finished backtest
print(analyze_results(result, context="AAPL daily, 2018-2024, 2bps costs"))
```

---

## Project layout

```
qbt/
  data.py         # data loading (yfinance + synthetic fallback)
  strategies.py   # signal generators
  engine.py       # vectorized backtest engine
  metrics.py      # performance statistics
  ai.py           # Claude-powered strategy generation + analysis
  cli.py          # command-line interface
examples/
  run_example.py
tests/
```

---

## How the AI works

`qbt.ai` talks to the Claude API with **prompt caching** on the long system prompt, so
repeated calls are cheap and fast.

- **`generate_strategy`** uses tool-use / structured output to force Claude to return a
  validated JSON `StrategySpec` (indicator + parameters), which maps onto the built-in
  strategies. No arbitrary code execution — safe by construction.
- **`analyze_results`** sends a compact summary of metrics and the equity curve and asks
  for a critique focused on robustness and overfitting.

If `ANTHROPIC_API_KEY` is unset, these functions raise a clear error and the rest of the
library works unchanged.

---

## Disclaimer

This is research/educational software. Backtested results are not indicative of future
performance. Nothing here is financial advice. Trade at your own risk.

## License

MIT — see [LICENSE](LICENSE).
