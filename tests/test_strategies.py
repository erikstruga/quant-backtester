import pandas as pd
import pytest

from qbt.data import synthetic_prices
from qbt.strategies import (
    REGISTRY,
    bollinger,
    momentum,
    rsi,
    rsi_mean_reversion,
    sma_crossover,
)


@pytest.fixture
def prices():
    return synthetic_prices("TEST", start="2018-01-01", end="2022-01-01")


def test_synthetic_prices_are_reproducible():
    a = synthetic_prices("ABC", start="2020-01-01", end="2021-01-01")
    b = synthetic_prices("ABC", start="2020-01-01", end="2021-01-01")
    pd.testing.assert_series_equal(a, b)
    c = synthetic_prices("XYZ", start="2020-01-01", end="2021-01-01")
    assert not a.equals(c)


def test_all_strategies_return_aligned_signals(prices):
    for name, fn in REGISTRY.items():
        signals = fn(prices)
        assert len(signals) == len(prices)
        assert signals.index.equals(prices.index)
        assert signals.between(-1.0, 1.0).all()


def test_sma_requires_fast_below_slow(prices):
    with pytest.raises(ValueError):
        sma_crossover(prices, fast=50, slow=20)


def test_rsi_is_bounded(prices):
    r = rsi(prices, period=14)
    assert r.between(0.0, 100.0).all()


def test_rsi_mean_reversion_holds_between_bands(prices):
    sig = rsi_mean_reversion(prices, period=14, lower=30, upper=55)
    assert set(sig.unique()).issubset({0.0, 1.0})


def test_bollinger_and_momentum_run(prices):
    assert bollinger(prices).notna().all()
    assert momentum(prices).notna().all()
