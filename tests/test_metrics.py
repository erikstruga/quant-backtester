import numpy as np
import pandas as pd
import pytest

from qbt.engine import run_backtest
from qbt.metrics import max_drawdown, sharpe, summary, total_return


def _prices_from_returns(returns):
    idx = pd.bdate_range("2020-01-01", periods=len(returns) + 1)
    prices = 100.0 * np.cumprod(np.concatenate([[1.0], 1.0 + np.asarray(returns)]))
    return pd.Series(prices, index=idx)


def test_summary_has_all_keys():
    prices = _prices_from_returns(np.full(60, 0.001))
    result = run_backtest(prices, pd.Series(1.0, index=prices.index), cost_bps=0.0)
    keys = {
        "total_return", "cagr", "annual_volatility", "sharpe", "sortino",
        "max_drawdown", "calmar", "win_rate", "trades", "final_equity",
    }
    assert set(summary(result)) == keys


def test_total_return_matches_steady_growth():
    prices = _prices_from_returns(np.full(10, 0.01))
    result = run_backtest(prices, pd.Series(1.0, index=prices.index), cost_bps=0.0)
    # Long the whole way (after one-bar lag) on a 1%/bar ramp.
    assert total_return(result) > 0.08


def test_max_drawdown_is_negative_for_a_dip():
    returns = [0.05, 0.05, -0.30, 0.02, 0.02]
    prices = _prices_from_returns(returns)
    result = run_backtest(prices, pd.Series(1.0, index=prices.index), cost_bps=0.0)
    assert max_drawdown(result) < 0


def test_sharpe_zero_when_no_volatility():
    prices = pd.Series(100.0, index=pd.bdate_range("2020-01-01", periods=30))
    result = run_backtest(prices, pd.Series(0.0, index=prices.index))
    assert sharpe(result) == pytest.approx(0.0)
