"""Performance metrics computed from a :class:`~qbt.engine.BacktestResult`."""

from __future__ import annotations

import numpy as np

from qbt.engine import BacktestResult


def _ann_factor(result: BacktestResult) -> int:
    return result.periods_per_year


def total_return(result: BacktestResult) -> float:
    return float(result.equity.iloc[-1] / result.equity.iloc[0] - 1.0)


def cagr(result: BacktestResult) -> float:
    eq = result.equity
    years = len(eq) / _ann_factor(result)
    if years <= 0:
        return 0.0
    growth = eq.iloc[-1] / eq.iloc[0]
    if growth <= 0:
        return -1.0
    return float(growth ** (1.0 / years) - 1.0)


def annual_volatility(result: BacktestResult) -> float:
    return float(result.returns.std(ddof=0) * np.sqrt(_ann_factor(result)))


def sharpe(result: BacktestResult, risk_free: float = 0.0) -> float:
    ann = _ann_factor(result)
    excess = result.returns - risk_free / ann
    sd = excess.std(ddof=0)
    if sd == 0:
        return 0.0
    return float(excess.mean() / sd * np.sqrt(ann))


def sortino(result: BacktestResult, risk_free: float = 0.0) -> float:
    ann = _ann_factor(result)
    excess = result.returns - risk_free / ann
    downside = excess.clip(upper=0.0)
    dd = np.sqrt((downside**2).mean())
    if dd == 0:
        return 0.0
    return float(excess.mean() / dd * np.sqrt(ann))


def max_drawdown(result: BacktestResult) -> float:
    eq = result.equity
    running_max = eq.cummax()
    drawdown = eq / running_max - 1.0
    return float(drawdown.min())


def calmar(result: BacktestResult) -> float:
    mdd = abs(max_drawdown(result))
    if mdd == 0:
        return 0.0
    return float(cagr(result) / mdd)


def win_rate(result: BacktestResult) -> float:
    active = result.returns[result.position != 0]
    if len(active) == 0:
        return 0.0
    return float((active > 0).mean())


def summary(result: BacktestResult, risk_free: float = 0.0) -> dict:
    """Return a dict of all headline performance statistics."""
    return {
        "total_return": total_return(result),
        "cagr": cagr(result),
        "annual_volatility": annual_volatility(result),
        "sharpe": sharpe(result, risk_free),
        "sortino": sortino(result, risk_free),
        "max_drawdown": max_drawdown(result),
        "calmar": calmar(result),
        "win_rate": win_rate(result),
        "trades": result.trades,
        "final_equity": float(result.equity.iloc[-1]),
    }


def format_summary(result: BacktestResult, risk_free: float = 0.0) -> str:
    """Human-readable summary table."""
    s = summary(result, risk_free)
    pct = {"total_return", "cagr", "annual_volatility", "max_drawdown", "win_rate"}
    lines = ["Performance summary", "-" * 32]
    labels = {
        "total_return": "Total return",
        "cagr": "CAGR",
        "annual_volatility": "Annual volatility",
        "sharpe": "Sharpe",
        "sortino": "Sortino",
        "max_drawdown": "Max drawdown",
        "calmar": "Calmar",
        "win_rate": "Win rate",
        "trades": "Trades",
        "final_equity": "Final equity",
    }
    for key, label in labels.items():
        value = s[key]
        if key in pct:
            cell = f"{value * 100:,.2f}%"
        elif key == "trades":
            cell = f"{value:d}"
        elif key == "final_equity":
            cell = f"${value:,.2f}"
        else:
            cell = f"{value:,.2f}"
        lines.append(f"{label:<20} {cell:>12}")
    return "\n".join(lines)
