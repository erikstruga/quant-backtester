"""AI features powered by Claude.

Two capabilities:

1. :func:`generate_strategy` — turn a plain-English description into a validated
   :class:`StrategySpec` (a built-in strategy + parameters). It uses Claude's tool-use
   feature for structured output, so the model can only return a strategy the engine
   already knows how to run. **No arbitrary code execution.**

2. :func:`analyze_results` — send a compact summary of a finished backtest and get a
   quant-grade critique focused on robustness and overfitting.

Both use **prompt caching** on the long system prompt so repeated calls are fast and
cheap. If ``ANTHROPIC_API_KEY`` is not set (or the ``anthropic`` package isn't
installed), these raise a clear :class:`AIUnavailable` error; the rest of the library
works without them.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import pandas as pd

from qbt.engine import BacktestResult
from qbt.metrics import summary
from qbt.strategies import REGISTRY

DEFAULT_MODEL = "claude-opus-4-8"

# Parameters each strategy accepts, with sane bounds advertised to the model.
_STRATEGY_PARAMS = {
    "buy_and_hold": {},
    "sma": {"fast": "int 2-100", "slow": "int 5-400 (must exceed fast)"},
    "ema": {"fast": "int 2-100", "slow": "int 5-400 (must exceed fast)"},
    "rsi": {"period": "int 2-50", "lower": "float 5-45", "upper": "float 50-95"},
    "bollinger": {"window": "int 5-100", "num_std": "float 1-4"},
    "momentum": {"lookback": "int 10-400"},
}


class AIUnavailable(RuntimeError):
    """Raised when AI features are requested but the API/SDK is not configured."""


@dataclass
class StrategySpec:
    """A structured, validated description of a strategy the engine can run."""

    strategy: str
    params: dict = field(default_factory=dict)
    rationale: str = ""

    def __post_init__(self):
        if self.strategy not in REGISTRY:
            raise ValueError(
                f"unknown strategy {self.strategy!r}; "
                f"choose from {sorted(REGISTRY)}"
            )

    def to_signals(self, prices: pd.Series) -> pd.Series:
        """Build the position series for this spec against ``prices``."""
        return REGISTRY[self.strategy](prices, **self.params)

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "params": self.params,
            "rationale": self.rationale,
        }


def _client():
    try:
        import anthropic  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - exercised only without the dep
        raise AIUnavailable(
            "The 'anthropic' package is not installed. Install with: pip install anthropic"
        ) from exc

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise AIUnavailable(
            "ANTHROPIC_API_KEY is not set. Export it or add it to a .env file to use AI features."
        )
    return anthropic.Anthropic(api_key=api_key)


def _strategy_catalog() -> str:
    lines = []
    for name, params in _STRATEGY_PARAMS.items():
        if params:
            param_str = ", ".join(f"{k} ({v})" for k, v in params.items())
        else:
            param_str = "no parameters"
        lines.append(f"- {name}: {param_str}")
    return "\n".join(lines)


# A long, stable system prompt — a perfect candidate for prompt caching.
_STRATEGY_SYSTEM = f"""You are a quantitative strategist that maps natural-language \
trading ideas onto a fixed catalog of backtestable strategies.

You MUST select exactly one strategy from this catalog and provide its parameters:

{_strategy_catalog()}

Rules:
- Choose the catalog strategy that best matches the user's intent.
- "Moving average crossover" / "golden cross" style ideas -> sma or ema.
- "Oversold/overbought", "RSI", "mean reversion on an oscillator" -> rsi.
- "Buy the dip below a band", "standard deviations from the mean" -> bollinger.
- "Trend following", "buy strength", "12-month return" -> momentum.
- "Just hold" / passive benchmark -> buy_and_hold.
- Respect every parameter bound. For sma/ema, fast must be strictly less than slow.
- Always call the `define_strategy` tool with your choice. Never answer in prose."""


_STRATEGY_TOOL = {
    "name": "define_strategy",
    "description": "Define the chosen strategy and its parameters.",
    "input_schema": {
        "type": "object",
        "properties": {
            "strategy": {
                "type": "string",
                "enum": list(REGISTRY.keys()),
                "description": "The catalog strategy that best matches the request.",
            },
            "params": {
                "type": "object",
                "description": "Parameter values for the chosen strategy (numbers only).",
            },
            "rationale": {
                "type": "string",
                "description": "One or two sentences explaining the mapping.",
            },
        },
        "required": ["strategy", "params"],
    },
}


def generate_strategy(description: str, *, model: str = DEFAULT_MODEL) -> StrategySpec:
    """Translate a natural-language ``description`` into a validated :class:`StrategySpec`."""
    client = _client()
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=[
            {
                "type": "text",
                "text": _STRATEGY_SYSTEM,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        tools=[_STRATEGY_TOOL],
        tool_choice={"type": "tool", "name": "define_strategy"},
        messages=[{"role": "user", "content": description}],
    )

    for block in response.content:
        if getattr(block, "type", None) == "tool_use" and block.name == "define_strategy":
            data = block.input
            params = {k: v for k, v in (data.get("params") or {}).items()}
            return StrategySpec(
                strategy=data["strategy"],
                params=params,
                rationale=data.get("rationale", ""),
            )

    raise AIUnavailable("Model did not return a structured strategy. Try rephrasing.")


_ANALYSIS_SYSTEM = """You are a rigorous quantitative analyst reviewing a single backtest.
Be concise, specific, and skeptical. Structure your reply as:

1. **Verdict** — one line: is this result compelling, mediocre, or a likely artifact?
2. **What's driving returns** — read the metrics together (Sharpe vs. drawdown vs. trades).
3. **Robustness & overfitting risks** — call out red flags: too few trades, suspiciously
   high Sharpe, regime dependence, look-ahead/survivorship caveats you can't rule out.
4. **What to try next** — 2-3 concrete, testable suggestions (parameter sweeps,
   out-of-sample splits, cost sensitivity, alternative universes).

Never give financial advice or predict future performance. Backtests are hypotheses."""


def _result_brief(result: BacktestResult, context: str = "") -> str:
    stats = summary(result)
    eq = result.equity
    # Downsample the equity curve to ~12 points so the model sees the shape cheaply.
    step = max(1, len(eq) // 12)
    curve = [round(float(v), 2) for v in eq.iloc[::step].tolist()]
    payload = {
        "context": context,
        "n_bars": int(len(eq)),
        "cost_bps": result.cost_bps,
        "metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in stats.items()},
        "equity_curve_sampled": curve,
    }
    return json.dumps(payload, indent=2)


def analyze_results(
    result: BacktestResult, *, context: str = "", model: str = DEFAULT_MODEL
) -> str:
    """Return Claude's quant-grade critique of a finished backtest."""
    client = _client()
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=[
            {
                "type": "text",
                "text": _ANALYSIS_SYSTEM,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[
            {
                "role": "user",
                "content": "Analyze this backtest:\n\n" + _result_brief(result, context),
            }
        ],
    )
    return "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )
