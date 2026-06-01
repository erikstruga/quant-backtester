import numpy as np
import pandas as pd
import pytest

from qbt.engine import run_backtest


def _const_prices(n=100, value=100.0):
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series(value, index=idx, dtype=float)


def _ramp_prices(n=100, start=100.0, step=1.0):
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series(start + step * np.arange(n), index=idx, dtype=float)


def test_flat_signal_preserves_capital():
    prices = _ramp_prices()
    signals = pd.Series(0.0, index=prices.index)
    result = run_backtest(prices, signals, initial_capital=10_000.0)
    assert result.equity.iloc[-1] == pytest.approx(10_000.0)
    assert result.trades == 0


def test_long_on_rising_prices_makes_money():
    prices = _ramp_prices()
    signals = pd.Series(1.0, index=prices.index)
    result = run_backtest(prices, signals, cost_bps=0.0)
    assert result.equity.iloc[-1] > result.initial_capital


def test_no_lookahead_signal_is_lagged():
    # Signal turns on at the last bar; with a one-bar lag it must never be acted on.
    prices = _ramp_prices()
    signals = pd.Series(0.0, index=prices.index)
    signals.iloc[-1] = 1.0
    result = run_backtest(prices, signals, cost_bps=0.0)
    assert result.equity.iloc[-1] == pytest.approx(result.initial_capital)


def test_costs_reduce_returns():
    prices = _ramp_prices()
    signals = pd.Series(1.0, index=prices.index)
    cheap = run_backtest(prices, signals, cost_bps=0.0)
    pricey = run_backtest(prices, signals, cost_bps=50.0)
    assert pricey.equity.iloc[-1] < cheap.equity.iloc[-1]


def test_requires_minimum_observations():
    prices = _const_prices(n=1)
    with pytest.raises(ValueError):
        run_backtest(prices, pd.Series(1.0, index=prices.index))


def test_trade_count_counts_entries():
    prices = _ramp_prices(n=10)
    signals = pd.Series([0, 1, 1, 0, 0, 1, 1, 1, 0, 1], index=prices.index, dtype=float)
    result = run_backtest(prices, signals, cost_bps=0.0)
    # After the one-bar execution lag the position series is
    # [0,0,1,1,0,0,1,1,1,0], which has 2 entries (0 -> nonzero). The final raw
    # entry is lagged off the end of the series, so it is correctly not counted.
    assert result.trades == 2
