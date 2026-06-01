"""Vectorized backtest engine.

Design choices that keep results honest:

* **No look-ahead.** A target position decided using bar *t*'s information is only
  *entered* on bar *t+1*. We implement this by shifting the signal forward one bar before
  applying it to returns.
* **Costs on turnover.** Transaction costs and slippage are charged proportional to the
  absolute change in position (turnover), in basis points.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class BacktestResult:
    """Container for a single backtest run."""

    equity: pd.Series          # portfolio value over time
    returns: pd.Series         # net per-bar returns
    position: pd.Series        # actual (lagged) position held each bar
    prices: pd.Series          # input price series
    initial_capital: float
    cost_bps: float
    periods_per_year: int

    @property
    def trades(self) -> int:
        """Number of round-trip entries (0 -> nonzero transitions)."""
        prev = self.position.shift(1).fillna(0.0)
        entries = ((prev == 0) & (self.position != 0)).sum()
        return int(entries)


def run_backtest(
    prices: pd.Series,
    signals: pd.Series,
    *,
    initial_capital: float = 10_000.0,
    cost_bps: float = 1.0,
    slippage_bps: float = 0.0,
    periods_per_year: int = 252,
) -> BacktestResult:
    """Run a vectorized backtest.

    Parameters
    ----------
    prices : pd.Series
        Close prices indexed by date.
    signals : pd.Series
        Target positions in ``{-1, 0, 1}`` (or fractional), aligned to ``prices``.
    initial_capital : float
        Starting portfolio value.
    cost_bps : float
        Transaction cost per unit of turnover, in basis points (1 bps = 0.01%).
    slippage_bps : float
        Additional execution cost per unit of turnover, in basis points.
    periods_per_year : int
        Used downstream for annualizing metrics (252 for daily data).
    """
    if not isinstance(prices, pd.Series):
        raise TypeError("prices must be a pandas Series")
    prices = prices.astype(float).dropna()
    if len(prices) < 2:
        raise ValueError("need at least 2 price observations to backtest")

    signals = signals.reindex(prices.index).fillna(0.0).astype(float)

    # Enter on the next bar to avoid look-ahead bias.
    position = signals.shift(1).fillna(0.0)

    asset_returns = prices.pct_change().fillna(0.0)
    gross = position * asset_returns

    # Turnover = |Δ position|; first bar's turnover is the size of the opening position.
    turnover = position.diff().abs()
    turnover.iloc[0] = abs(position.iloc[0])
    costs = turnover * (cost_bps + slippage_bps) / 10_000.0

    net = gross - costs
    equity = (1.0 + net).cumprod() * initial_capital
    equity.name = "equity"

    return BacktestResult(
        equity=equity,
        returns=net.rename("returns"),
        position=position.rename("position"),
        prices=prices,
        initial_capital=initial_capital,
        cost_bps=cost_bps,
        periods_per_year=periods_per_year,
    )
