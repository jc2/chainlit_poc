"""Unit tests for the human-escalation flow in the deterministic orchestrator.

Covers the two new behaviors:
1. report_human_escalation + EscalationCard on NeedsHumanEscalation and on runtime
   errors (with a deterministic fallback when the agent didn't file the case).
2. check_pending_escalation gate: an identified patient with an open case is
   blocked and the flow ends, with the same card.

Agents and the single MCP boundary (orch.call_ehr_tool) are stubbed, so these run
with NO LLM and NO MCP server.
"""

from __future__ import annotations

import pytest

import src.orchestration.orchestrator as orch
from src.core import MilestoneCard
from src.orchestration.contracts import NeedsHumanEscalation, TriageIntent
from src.orchestration.orchestrator import TurnInput, run_turn
from src.orchestration.streaming import TurnContext


def _capturing_ctx() -> tuple[TurnContext, list]:
    """A ctx whose event sink records every emitted AgentEvent for assertions."""
    events: list = []

    async def sink(ev) -> None:
        events.append(ev)

    return TurnContext(model=None, model_settings=None, event_sink=sink), events


def _fake(result):
    async def _impl(*args, **kwargs):
        return result, []

    return _impl


def _boom(*a, **k):
    raise AssertionError("this agent must NOT run in this scenario")


def _escalation_cards(events: list) -> list[MilestoneCard]:
    return [e for e in events if isinstance(e, MilestoneCard) and e.kind == "escalation"]


# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------
def test_needs_human_escalation_link_fields_default_empty():
    esc = NeedsHumanEscalation(reason="r", context_summary="c", patient_reply="p")
    assert esc.escalation_id == ""
    assert esc.view_url == ""


# ---------------------------------------------------------------------------
# Pending-case gate (check_pending_escalation)
# ---------------------------------------------------------------------------
def _pending_call(monkeypatch):
    async def _call(tool_name, args, patient_id=None):
        if tool_name == "check_pending_escalation":
            return {
                "has_pending": True,
                "pending_count": 1,
                "cases": [
                    {
                        "escalation_id": "ESC-9",
                        "initial_intent": "refill",
                        "created_at": "2026-06-01",
                        "view_url": "https://ehr.test/escalations/ESC-9",
                    }
                ],
            }
        return {}

    monkeypatch.setattr(orch, "call_ehr_tool", _call)


async def test_pending_case_blocks_identified_patient(monkeypatch):
    _pending_call(monkeypatch)
    monkeypatch.setattr(orch, "process_triage_message", _boom)  # never routes
    ctx, events = _capturing_ctx()

    out = await run_turn(TurnInput(message="quiero una cita", patient_id="PAT-001"), ctx)

    assert out.response_text == orch._PENDING_BLOCK_MESSAGE
    assert out.active_intent is None
    cards = _escalation_cards(events)
    assert len(cards) == 1
    assert cards[0].props["pending"] is True
    assert cards[0].props["view_url"] == "https://ehr.test/escalations/ESC-9"


async def test_pending_gate_drops_sticky_lock_and_ends_flow(monkeypatch):
    _pending_call(monkeypatch)
    monkeypatch.setattr(orch, "process_refill_message", _boom)  # locked specialist skipped
    ctx, _ = _capturing_ctx()

    out = await run_turn(
        TurnInput(message="otra cosa", patient_id="PAT-001", active_intent=TriageIntent.REFILL),
        ctx,
    )

    assert out.response_text == orch._PENDING_BLOCK_MESSAGE
    assert out.active_intent is None  # lock dropped, flow ended


async def test_just_identified_patient_with_pending_case_is_blocked(monkeypatch):
    from src.orchestration.contracts import PatientIdentified

    ident = PatientIdentified(
        patient_id="PAT-007", patient_name="Ana", patient_reply="Found you! How can I help?"
    )
    monkeypatch.setattr(orch, "process_identification_message", _fake(ident))
    monkeypatch.setattr(orch, "process_triage_message", _boom)
    _pending_call(monkeypatch)
    ctx, events = _capturing_ctx()

    out = await run_turn(TurnInput(message="soy Ana"), ctx)  # patient_id None at entry

    assert out.patient_id == "PAT-007"
    assert out.response_text == orch._PENDING_BLOCK_MESSAGE  # not the warm welcome
    assert len(_escalation_cards(events)) == 1


# ---------------------------------------------------------------------------
# Escalation filing (report_human_escalation) + card
# ---------------------------------------------------------------------------
async def test_specialist_escalation_files_case_and_shows_card(monkeypatch):
    esc = NeedsHumanEscalation(
        reason="payment dispute",
        context_summary="patient disputes a charge",
        patient_reply="Te conecto con una persona de facturacion.",
    )
    monkeypatch.setattr(orch, "process_billing_message", _fake(esc))
    ctx, events = _capturing_ctx()

    out = await run_turn(
        TurnInput(
            message="quiero disputar un cargo",
            patient_id="PAT-001",
            active_intent=TriageIntent.BILLING_QUESTION,
        ),
        ctx,
    )

    assert out.response_text == "Te conecto con una persona de facturacion."
    assert out.active_intent is None
    assert out.events == [esc]
    cards = _escalation_cards(events)
    assert len(cards) == 1
    # The agent left view_url empty -> deterministic fallback filled it.
    assert cards[0].props["view_url"] == "https://ehr.test/escalations/ESC-TEST"
    assert cards[0].props["pending"] is False


async def test_escalation_uses_agent_link_without_fallback(monkeypatch):
    esc = NeedsHumanEscalation(
        reason="needs nurse",
        context_summary="clinical question",
        patient_reply="Una enfermera te contactara.",
        escalation_id="ESC-AGENT",
        view_url="https://agent.link/ESC-AGENT",
    )
    monkeypatch.setattr(orch, "process_refill_message", _fake(esc))

    called: list[str] = []

    async def _recording_call(tool_name, args, patient_id=None):
        called.append(tool_name)
        if tool_name == "check_pending_escalation":
            return {"has_pending": False, "pending_count": 0, "cases": []}
        raise AssertionError("report_human_escalation must NOT be called when the agent filed it")

    monkeypatch.setattr(orch, "call_ehr_tool", _recording_call)
    ctx, events = _capturing_ctx()

    out = await run_turn(
        TurnInput(message="refill help", patient_id="PAT-001", active_intent=TriageIntent.REFILL),
        ctx,
    )

    assert out.response_text == "Una enfermera te contactara."
    assert "report_human_escalation" not in called
    cards = _escalation_cards(events)
    assert cards[0].props["view_url"] == "https://agent.link/ESC-AGENT"


# ---------------------------------------------------------------------------
# Runtime error -> escalate to a human (not a bare crash)
# ---------------------------------------------------------------------------
async def test_runtime_error_files_escalation_and_replies(monkeypatch):
    def _raise(*a, **k):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(orch, "process_triage_message", _raise)
    ctx, events = _capturing_ctx()

    out = await run_turn(TurnInput(message="hola", patient_id="PAT-001"), ctx)

    assert out.response_text == orch._RUNTIME_ESCALATION_MESSAGE
    assert any(isinstance(e, NeedsHumanEscalation) for e in out.events)
    cards = _escalation_cards(events)
    assert len(cards) == 1
    assert cards[0].props["view_url"] == "https://ehr.test/escalations/ESC-TEST"


async def test_transient_error_asks_retry_without_filing_case(monkeypatch):
    import asyncio

    def _raise(*a, **k):
        raise asyncio.TimeoutError("provider overloaded")

    monkeypatch.setattr(orch, "process_scheduling_message", _raise)

    filed: list[str] = []

    async def _call(tool_name, args, patient_id=None):
        filed.append(tool_name)
        if tool_name == "check_pending_escalation":
            return {"has_pending": False, "pending_count": 0, "cases": []}
        return {}

    monkeypatch.setattr(orch, "call_ehr_tool", _call)
    ctx, events = _capturing_ctx()

    out = await run_turn(
        TurnInput(
            message="quiero una cita",
            patient_id="PAT-001",
            active_intent=TriageIntent.SCHEDULING,
        ),
        ctx,
    )

    assert out.response_text == orch._RUNTIME_TRANSIENT_MESSAGE
    assert out.active_intent == TriageIntent.SCHEDULING  # lock kept so they can retry
    assert _escalation_cards(events) == []  # no human case filed for a transient blip
    assert "report_human_escalation" not in filed


async def test_runtime_error_reraises_when_filing_fails(monkeypatch):
    def _raise(*a, **k):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(orch, "process_triage_message", _raise)

    async def _call(tool_name, args, patient_id=None):
        if tool_name == "check_pending_escalation":
            return {"has_pending": False, "pending_count": 0, "cases": []}
        raise RuntimeError("EHR unreachable")

    monkeypatch.setattr(orch, "call_ehr_tool", _call)
    ctx, _ = _capturing_ctx()

    with pytest.raises(RuntimeError):
        await run_turn(TurnInput(message="hola", patient_id="PAT-001"), ctx)
