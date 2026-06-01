"""qbt — AI-powered quantitative strategy backtester."""

from qbt.engine import BacktestResult, run_backtest
from qbt.metrics import summary

__version__ = "0.1.0"

__all__ = ["run_backtest", "BacktestResult", "summary", "__version__"]
