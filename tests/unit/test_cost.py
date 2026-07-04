"""Layer: cost computation (src/agent/pricing).

Pure. Verifies the USD breakdown is computed from tokens and the price table, and
that unknown models fall back to default pricing.
"""

from src.agent.pricing import DEFAULT_PRICING, MODEL_PRICING, estimate_cost


def test_litellm_model_id_uses_table_prices():
    c = estimate_cost("anthropic/haiku-4.5", input_tokens=1_000_000, output_tokens=1_000_000)
    assert c["input_usd"] == 1.0
    assert c["output_usd"] == 5.0
    assert c["total_usd"] == 6.0


def test_cost_uses_table_prices():
    # Haiku 4.5: $1 / 1M input, $5 / 1M output.
    c = estimate_cost("claude-haiku-4-5", input_tokens=1_000_000, output_tokens=1_000_000)
    assert c["input_usd"] == 1.0
    assert c["output_usd"] == 5.0
    assert c["total_usd"] == 6.0
    assert c["price_input_1m"] == 1.0


def test_cost_is_proportional_to_tokens():
    c = estimate_cost("claude-haiku-4-5", input_tokens=500_000, output_tokens=0)
    assert c["input_usd"] == 0.5
    assert c["output_usd"] == 0.0


def test_dated_model_id_resolves_by_family():
    c = estimate_cost("claude-sonnet-4-5-20250929", input_tokens=1_000_000, output_tokens=0)
    assert c["price_input_1m"] == MODEL_PRICING["claude-sonnet-4-5"]["input"]


def test_unknown_model_uses_default_pricing():
    c = estimate_cost("some/unknown-model", input_tokens=1_000_000, output_tokens=0)
    assert c["price_input_1m"] == DEFAULT_PRICING["input"]
    assert c["input_usd"] == DEFAULT_PRICING["input"]
