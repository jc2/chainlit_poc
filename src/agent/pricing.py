"""Cost computation for Anthropic Claude models via LiteLLM proxy.

The proxy may return a real cost header (`x-litellm-response-cost`), but with
streaming we compute cost from token counts and a per-model price table. Pure
and unit-testable.
"""

from __future__ import annotations

# Per-model pricing - USD per 1,000,000 tokens (input, output). Public Anthropic
# list prices; adjust freely (this is a POC). Output already includes the tokens
# spent on extended thinking (Anthropic bills reasoning as output).
MODEL_PRICING: dict[str, dict[str, float]] = {
    "anthropic/haiku-4.5": {"input": 1.00, "output": 5.00},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
    "anthropic/sonnet-4.5": {"input": 3.00, "output": 15.00},
    "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
    "anthropic/opus-4.1": {"input": 15.00, "output": 75.00},
    "claude-opus-4-1": {"input": 15.00, "output": 75.00},
}
# Used when the active model isn't in the table above.
DEFAULT_PRICING = {"input": 1.00, "output": 5.00}


# Family keyword -> price, so dated ids (e.g. claude-haiku-4-5-20251001) resolve.
_FAMILY_PRICING = {
    "haiku": MODEL_PRICING["anthropic/haiku-4.5"],
    "sonnet": MODEL_PRICING["anthropic/sonnet-4.5"],
    "opus": MODEL_PRICING["anthropic/opus-4.1"],
}


def _resolve(model: str) -> dict[str, float]:
    if model in MODEL_PRICING:
        return MODEL_PRICING[model]
    lowered = model.lower()
    for family, price in _FAMILY_PRICING.items():
        if family in lowered:
            return price
    return DEFAULT_PRICING


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> dict[str, float]:
    """Compute the USD cost of a turn from token counts and the price table.

    Returns a breakdown so the UI can show where the money went.
    """
    pricing = _resolve(model)
    cost_input = input_tokens / 1_000_000 * pricing["input"]
    cost_output = output_tokens / 1_000_000 * pricing["output"]
    return {
        "input_usd": cost_input,
        "output_usd": cost_output,
        "total_usd": cost_input + cost_output,
        "price_input_1m": pricing["input"],
        "price_output_1m": pricing["output"],
    }
