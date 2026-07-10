"""Unit tests for the human-escalation flow in the deterministic orchestrator.

Covers the two behaviors:
1. Escalations are filed as CollaborationWorkflow instances (the EHR has no
   escalation tool anymore): on NeedsHumanEscalation and on runtime errors the
   orchestrator starts the 'human-escalation-triage' workflow deterministically
   when the agent didn't, and shows the escalation card.
2. check_pending_escalation gate: an identified patient with an open EHR case is
   blocked and the flow ends, with the same card.

Agents and both MCP boundaries (orch.call_ehr_tool, orch.start_workflow_instance)
are stubbed, so these run with NO LLM and NO MCP servers.
"""

from __future__ import annotations

import pytest

import src.orchestration.orchestrator as orch
from src.orchestration.agent_common import TurnContext
from src.orchestration.contracts import (
    ESCALATION_WORKFLOW,
    MilestoneCard,
    NeedsHumanEscalation,
    TriageIntent,
)
from src.orchestration.orchestrator import SessionState, run_turn


def _fake(result):
    async def _impl(*args, **kwargs):
        return result, []

    return _impl


def _boom(*a, **k):
    raise AssertionError("this agent must NOT run in this scenario")


def _escalation_cards(cards: list[MilestoneCard]) -> list[MilestoneCard]:
    return [c for c in cards if c.kind == "escalation"]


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

    state = SessionState(patient_id="PAT-001")
    result = await run_turn("quiero una cita", state, TurnContext())

    assert result.reply == orch._PENDING_BLOCK_MESSAGE
    assert state.active_intent is None
    cards = _escalation_cards(result.cards)
    assert len(cards) == 1
    assert cards[0].props["pending"] is True
    assert cards[0].props["view_url"] == "https://ehr.test/escalations/ESC-9"


async def test_pending_gate_drops_sticky_lock_and_ends_flow(monkeypatch):
    _pending_call(monkeypatch)
    monkeypatch.setattr(orch, "process_refill_message", _boom)  # locked specialist skipped

    state = SessionState(patient_id="PAT-001", active_intent=TriageIntent.REFILL)
    result = await run_turn("otra cosa", state, TurnContext())

    assert result.reply == orch._PENDING_BLOCK_MESSAGE
    assert state.active_intent is None  # lock dropped, flow ended


async def test_just_identified_patient_with_pending_case_is_blocked(monkeypatch):
    from src.orchestration.contracts import PatientIdentified

    ident = PatientIdentified(
        patient_id="PAT-007", patient_name="Ana", patient_reply="Found you! How can I help?"
    )
    monkeypatch.setattr(orch, "process_identification_message", _fake(ident))
    monkeypatch.setattr(orch, "process_triage_message", _boom)
    _pending_call(monkeypatch)

    state = SessionState()  # patient_id None at entry
    result = await run_turn("soy Ana", state, TurnContext())

    assert state.patient_id == "PAT-007"
    assert result.reply == orch._PENDING_BLOCK_MESSAGE  # not the warm welcome
    assert len(_escalation_cards(result.cards)) == 1


# ---------------------------------------------------------------------------
# Escalation filing (CollaborationWorkflow instance) + card
# ---------------------------------------------------------------------------
async def test_specialist_escalation_starts_workflow_and_shows_card(monkeypatch):
    esc = NeedsHumanEscalation(
        reason="payment dispute",
        context_summary="patient disputes a charge",
        patient_reply="Te conecto con una persona de facturacion.",
    )
    monkeypatch.setattr(orch, "process_billing_message", _fake(esc))

    started: list[tuple[str, dict]] = []

    async def _start(workflow_name, inputs, label=""):
        started.append((workflow_name, inputs))
        return {"instance_id": 42, "template": workflow_name}

    monkeypatch.setattr(orch, "start_workflow_instance", _start)

    state = SessionState(
        patient_id="PAT-001",
        active_intent=TriageIntent.BILLING_QUESTION,
        demographics={"reported_name": "John Smith", "reported_phone": "555-0101"},
    )
    result = await run_turn("quiero disputar un cargo", state, TurnContext())

    assert result.reply == "Te conecto con una persona de facturacion."
    assert state.active_intent is None
    # The agent left escalation_id empty -> the deterministic fallback started
    # the escalation workflow with the full context bundle.
    assert [name for name, _ in started] == [ESCALATION_WORKFLOW]
    context = started[0][1]["escalation_context"]
    assert "John Smith" in context and "payment dispute" in context
    cards = _escalation_cards(result.cards)
    assert len(cards) == 1
    assert cards[0].props["escalation_id"] == "42"
    # Offline workflow cases have no public page.
    assert cards[0].props["view_url"] == ""
    assert cards[0].props["pending"] is False


async def test_escalation_uses_agent_instance_without_fallback(monkeypatch):
    esc = NeedsHumanEscalation(
        reason="needs nurse",
        context_summary="clinical question",
        patient_reply="Una enfermera te contactara.",
        escalation_id="17",  # the agent already started the workflow itself
    )
    monkeypatch.setattr(orch, "process_refill_message", _fake(esc))

    async def _must_not_start(*a, **k):
        raise AssertionError("the workflow must NOT be started again when the agent filed it")

    monkeypatch.setattr(orch, "start_workflow_instance", _must_not_start)

    state = SessionState(patient_id="PAT-001", active_intent=TriageIntent.REFILL)
    result = await run_turn("refill help", state, TurnContext())

    assert result.reply == "Una enfermera te contactara."
    cards = _escalation_cards(result.cards)
    assert cards[0].props["escalation_id"] == "17"


# ---------------------------------------------------------------------------
# Runtime error -> escalate to a human (not a bare crash)
# ---------------------------------------------------------------------------
async def test_runtime_error_files_escalation_and_replies(monkeypatch):
    def _raise(*a, **k):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(orch, "process_triage_message", _raise)

    state = SessionState(patient_id="PAT-001")
    result = await run_turn("hola", state, TurnContext())

    assert result.reply == orch._RUNTIME_ESCALATION_MESSAGE
    cards = _escalation_cards(result.cards)
    assert len(cards) == 1
    assert cards[0].props["escalation_id"] == "42"  # conftest FAKE_INSTANCE


async def test_transient_error_asks_retry_without_filing_case(monkeypatch):
    import asyncio

    def _raise(*a, **k):
        raise asyncio.TimeoutError("provider overloaded")

    monkeypatch.setattr(orch, "process_scheduling_message", _raise)

    started: list[str] = []

    async def _start(workflow_name, inputs, label=""):
        started.append(workflow_name)
        return {"instance_id": 42}

    monkeypatch.setattr(orch, "start_workflow_instance", _start)

    state = SessionState(patient_id="PAT-001", active_intent=TriageIntent.SCHEDULING)
    result = await run_turn("quiero una cita", state, TurnContext())

    assert result.reply == orch._RUNTIME_TRANSIENT_MESSAGE
    assert state.active_intent == TriageIntent.SCHEDULING  # lock kept so they can retry
    assert _escalation_cards(result.cards) == []  # no human case filed for a transient blip
    assert started == []


async def test_runtime_error_reraises_when_filing_fails(monkeypatch):
    def _raise(*a, **k):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(orch, "process_triage_message", _raise)

    async def _start(workflow_name, inputs, label=""):
        raise RuntimeError("CollaborationWorkflow unreachable")

    monkeypatch.setattr(orch, "start_workflow_instance", _start)

    with pytest.raises(RuntimeError):
        await run_turn("hola", SessionState(patient_id="PAT-001"), TurnContext())
