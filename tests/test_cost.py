"""Layer: cost computation (src/cost).

Pure. Verifies the USD breakdown is computed from tokens and the price table,
and that unknown models fall back to default pricing.
"""

from src.agent.pricing import DEFAULT_PRICING, MODEL_PRICING, estimate_cost


def test_cost_uses_calibrated_prices_for_star_model():
    # Gemini 3.1 Pro was calibrated at $2 / 1M input, $12 / 1M output.
    c = estimate_cost("vertex/gemini-3.1-pro-preview", input_tokens=1_000_000, output_tokens=1_000_000)
    assert c["input_usd"] == 2.0
    assert c["output_usd"] == 12.0
    assert c["total_usd"] == 14.0
    assert c["price_input_1m"] == 2.0


def test_cost_is_proportional_to_tokens():
    c = estimate_cost("vertex/gemini-3.1-pro-preview", input_tokens=500_000, output_tokens=0)
    assert c["input_usd"] == 1.0  # half of $2
    assert c["output_usd"] == 0.0


def test_unknown_model_uses_default_pricing():
    c = estimate_cost("some/unknown-model", input_tokens=1_000_000, output_tokens=0)
    assert c["price_input_1m"] == DEFAULT_PRICING["input"]
    assert c["input_usd"] == DEFAULT_PRICING["input"]


def test_pricing_table_has_the_default_model():
    assert "vertex/gemini-3.1-pro-preview" in MODEL_PRICING
