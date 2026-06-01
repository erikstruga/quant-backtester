"""Signal generators.

Each strategy takes a price ``pd.Series`` and returns a ``pd.Series`` of *target
positions* aligned to the same index. Positions are in ``{-1, 0, 1}`` (or fractional),
where ``1`` is fully long, ``-1`` fully short, ``0`` flat. The engine handles execution
lag and costs, so strategies here are pure and look-ahead free in their own right.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# --- indicator helpers -------------------------------------------------------

def rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index."""
    delta = prices.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.fillna(50.0)


# --- strategies --------------------------------------------------------------

def buy_and_hold(prices: pd.Series) -> pd.Series:
    return pd.Series(1.0, index=prices.index, name="buy_and_hold")


def sma_crossover(prices: pd.Series, fast: int = 20, slow: int = 50) -> pd.Series:
    """Long when the fast simple moving average is above the slow one, else flat."""
    if fast >= slow:
        raise ValueError("fast window must be smaller than slow window")
    fast_ma = prices.rolling(fast).mean()
    slow_ma = prices.rolling(slow).mean()
    signal = (fast_ma > slow_ma).astype(float)
    return signal.rename("sma_crossover")


def ema_crossover(prices: pd.Series, fast: int = 12, slow: int = 26) -> pd.Series:
    if fast >= slow:
        raise ValueError("fast window must be smaller than slow window")
    fast_ma = prices.ewm(span=fast, adjust=False).mean()
    slow_ma = prices.ewm(span=slow, adjust=False).mean()
    signal = (fast_ma > slow_ma).astype(float)
    return signal.rename("ema_crossover")


def rsi_mean_reversion(
    prices: pd.Series, period: int = 14, lower: float = 30.0, upper: float = 55.0
) -> pd.Series:
    """Go long when RSI drops below ``lower``; exit when it rises back above ``upper``.

    Uses stateful hysteresis so the position is held between the entry and exit bands.
    """
    r = rsi(prices, period)
    pos = np.zeros(len(r))
    holding = False
    for i, value in enumerate(r.to_numpy()):
        if not holding and value < lower:
            holding = True
        elif holding and value > upper:
            holding = False
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=prices.index, name="rsi_mean_reversion")


def bollinger(prices: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.Series:
    """Long when price closes below the lower band; exit at the moving average."""
    ma = prices.rolling(window).mean()
    sd = prices.rolling(window).std()
    lower = ma - num_std * sd
    pos = np.zeros(len(prices))
    holding = False
    p = prices.to_numpy()
    lo = lower.to_numpy()
    mid = ma.to_numpy()
    for i in range(len(prices)):
        if np.isnan(lo[i]):
            pos[i] = 0.0
            continue
        if not holding and p[i] < lo[i]:
            holding = True
        elif holding and p[i] > mid[i]:
            holding = False
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=prices.index, name="bollinger")


def momentum(prices: pd.Series, lookback: int = 90) -> pd.Series:
    """Time-series momentum: long when trailing ``lookback`` return is positive."""
    trailing = prices.pct_change(lookback)
    signal = (trailing > 0).astype(float)
    return signal.rename("momentum")


REGISTRY = {
    "buy_and_hold": buy_and_hold,
    "sma": sma_crossover,
    "ema": ema_crossover,
    "rsi": rsi_mean_reversion,
    "bollinger": bollinger,
    "momentum": momentum,
}
