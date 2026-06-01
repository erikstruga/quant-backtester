"""Data loading: live prices via yfinance, with an offline synthetic fallback.

The synthetic generator is deterministic for a given symbol+date range (seeded from the
symbol name), so tests and demos are fully reproducible and never touch the network.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


def _seed_from_symbol(symbol: str) -> int:
    digest = hashlib.sha256(symbol.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def synthetic_prices(
    symbol: str = "DEMO",
    start: str = "2015-01-01",
    end: str | None = None,
    *,
    start_price: float = 100.0,
    annual_drift: float = 0.07,
    annual_vol: float = 0.20,
) -> pd.Series:
    """Generate a reproducible geometric-Brownian-motion price series (business days)."""
    end = end or pd.Timestamp.today().normalize().strftime("%Y-%m-%d")
    index = pd.bdate_range(start=start, end=end)
    if len(index) == 0:
        raise ValueError(f"Empty date range: {start} .. {end}")

    rng = np.random.default_rng(_seed_from_symbol(symbol))
    dt = 1.0 / 252.0
    mu, sigma = annual_drift, annual_vol
    shocks = rng.normal(
        loc=(mu - 0.5 * sigma**2) * dt,
        scale=sigma * np.sqrt(dt),
        size=len(index),
    )
    log_path = np.cumsum(shocks)
    prices = start_price * np.exp(log_path)
    return pd.Series(prices, index=index, name=symbol)


def load_prices(
    symbol: str,
    start: str = "2015-01-01",
    end: str | None = None,
    *,
    synthetic: bool = False,
) -> pd.Series:
    """Load a daily close-price series for ``symbol``.

    Tries Yahoo Finance via ``yfinance`` first. If ``yfinance`` is unavailable, the
    download fails, or ``synthetic=True``, returns a reproducible synthetic series so the
    rest of the toolkit works fully offline.
    """
    if synthetic:
        return synthetic_prices(symbol, start, end)

    try:
        import yfinance as yf  # noqa: PLC0415  (optional dependency, imported lazily)

        df = yf.download(
            symbol, start=start, end=end, progress=False, auto_adjust=True
        )
        if df is not None and not df.empty:
            close = df["Close"]
            if isinstance(close, pd.DataFrame):  # multi-column edge case
                close = close.iloc[:, 0]
            close = close.dropna()
            close.name = symbol
            if len(close) > 0:
                return close.astype(float)
    except Exception:  # noqa: BLE001 — any failure falls back to synthetic data
        pass

    return synthetic_prices(symbol, start, end)
