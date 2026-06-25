"""Layer: the framework-agnostic contract (src/core).

Pure, no I/O. Verifies the data shapes that both producers and consumers rely on:
computed fields, JSON serialization (React-readiness) and the discriminated-union
round-trip (a JS/Python consumer can parse the stream back by `type`).
"""

from pydantic import TypeAdapter

from src.core import (
    AgentEvent,
    ConversationTurn,
    CostBreakdown,
    ModelInfo,
    ReasoningDelta,
    RunFinished,
    RunOptions,
    TokenUsage,
    ToolStarted,
    TurnMetrics,
)


def test_token_usage_total_is_computed_and_serialized():
    usage = TokenUsage(input_tokens=100, output_tokens=40, reasoning_tokens=30, text_tokens=10)
    assert usage.total_tokens == 140
    # computed field must appear in JSON so the UI doesn't have to recompute it
    assert usage.model_dump()["total_tokens"] == 140


def test_turn_metrics_serializes_to_json():
    m = TurnMetrics(
        model="vertex/gemini-3.1-pro-preview",
        usage=TokenUsage(input_tokens=10, output_tokens=5),
        cost=CostBreakdown(total_usd=0.01),
    )
    data = m.model_dump()
    assert data["model"] == "vertex/gemini-3.1-pro-preview"
    assert data["usage"]["total_tokens"] == 15
    assert data["cost"]["total_usd"] == 0.01
    assert isinstance(data["provider_meta"], list)


def test_events_carry_a_type_discriminator():
    assert ReasoningDelta(delta="x").type == "reasoning_delta"
    assert ToolStarted(call_id="1", name="calc").type == "tool_started"
    assert ToolStarted(call_id="1", name="calc").transport == "native"  # default


def test_agent_event_union_roundtrips_from_json():
    """A consumer behind a network boundary must be able to parse raw JSON back
    into the right event class using the `type` field."""
    adapter = TypeAdapter(AgentEvent)
    original = RunFinished(
        answer="hi",
        metrics=TurnMetrics(model="m", usage=TokenUsage(output_tokens=3)),
    )
    as_json = original.model_dump()
    parsed = adapter.validate_python(as_json)
    assert isinstance(parsed, RunFinished)
    assert parsed.answer == "hi"
    assert parsed.metrics.usage.output_tokens == 3


def test_session_types_have_sane_defaults():
    assert ConversationTurn(role="user", content="hi").role == "user"
    opts = RunOptions(model="m")
    assert opts.reasoning_effort == "low" and opts.temperature == 0.7
    assert ModelInfo(id="m", label="M").supports_reasoning is False
