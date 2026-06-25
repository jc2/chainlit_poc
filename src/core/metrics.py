"""Framework-agnostic metric structures.

These describe "what a turn cost" in a way that ANY agent can fill in and ANY UI
can render (token cards, cost badges, debug panels…). Pure Pydantic, so they
serialize to JSON out of the box — ready to ship to a React frontend over
SSE/WebSocket, not just to Chainlit.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, computed_field


class TokenUsage(BaseModel):
    """Token counts for a turn, with the reasoning/text split when available."""

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0  # subset of output_tokens spent "thinking"
    text_tokens: int = 0  # subset of output_tokens that is visible answer

    @computed_field  # included in model_dump()/JSON so the UI doesn't recompute it
    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class CostBreakdown(BaseModel):
    """Monetary cost of a turn in USD, plus the unit prices used to compute it."""

    input_usd: float = 0.0
    output_usd: float = 0.0
    total_usd: float = 0.0
    price_input_per_1m: float = 0.0
    price_output_per_1m: float = 0.0


class TurnMetrics(BaseModel):
    """Everything a UI needs to summarize a finished turn."""

    model: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost: CostBreakdown = Field(default_factory=CostBreakdown)
    latency_s: float = 0.0
    requests: int = 0  # LLM round-trips (>1 when tools were called)
    tool_calls: int = 0
    # Opaque provider metadata (e.g. LiteLLM x-litellm-* headers) for debugging.
    provider_meta: list[dict] = Field(default_factory=list)
