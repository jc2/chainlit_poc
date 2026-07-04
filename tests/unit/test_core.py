"""Layer: the framework-agnostic contract (src/core).

Pure, no I/O. Verifies the data shapes both producers and consumers rely on:
computed fields, JSON serialization (React-readiness) and the discriminated-union
round-trip (a JS/Python consumer can parse the stream back by `type`).
"""

from pydantic import TypeAdapter

from src.core import (
    AgentEvent,
    ConversationTurn,
    CostBreakdown,
    MilestoneCard,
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
    assert usage.model_dump()["total_tokens"] == 140


def test_turn_metrics_serializes_to_json():
    m = TurnMetrics(
        model="claude-haiku-4-5",
        usage=TokenUsage(input_tokens=10, output_tokens=5),
        cost=CostBreakdown(total_usd=0.01),
    )
    data = m.model_dump()
    assert data["model"] == "claude-haiku-4-5"
    assert data["usage"]["total_tokens"] == 15
    assert data["cost"]["total_usd"] == 0.01
    assert isinstance(data["provider_meta"], list)


def test_events_carry_a_type_discriminator():
    assert ReasoningDelta(delta="x").type == "reasoning_delta"
    assert ToolStarted(call_id="1", name="calc").type == "tool_started"
    assert ToolStarted(call_id="1", name="calc").server == "local"  # default


def test_milestone_card_event_round_trips():
    ev = MilestoneCard(kind="patient", props={"patient_id": "PAT-001"})
    assert ev.type == "milestone_card"
    assert ev.props["patient_id"] == "PAT-001"


def test_agent_event_union_roundtrips_from_json():
    """A consumer behind a network boundary must parse raw JSON back into the
    right event class using the `type` field."""
    adapter = TypeAdapter(AgentEvent)

    parsed = adapter.validate_python(
        RunFinished(
            answer="hi",
            metrics=TurnMetrics(model="m", usage=TokenUsage(output_tokens=3)),
        ).model_dump()
    )
    assert isinstance(parsed, RunFinished)
    assert parsed.answer == "hi"

    parsed_ms = adapter.validate_python(
        MilestoneCard(kind="cost", props={"estimated_cost": 42}).model_dump()
    )
    assert isinstance(parsed_ms, MilestoneCard)


def test_session_types_have_sane_defaults():
    assert ConversationTurn(role="user", content="hi").role == "user"
    opts = RunOptions(model="m")
    assert opts.reasoning_effort == "low" and opts.temperature == 0.7
    assert ModelInfo(id="m", label="M").supports_reasoning is False
