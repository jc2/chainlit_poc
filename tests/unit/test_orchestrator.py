"""Unit tests for the deterministic orchestrator: identification, Sticky Routing
and the A2A handler.

The agents (identification, triage, specialists) are monkeypatched to return typed
DTOs directly, so these tests run with NO LLM and NO MCP. They exercise the pure
control flow: the identity gate, how the lock engages/releases, and how each DTO
maps to the patient-facing reply + event.
"""

from __future__ import annotations

import src.orchestration.orchestrator as orch
from src.orchestration.contracts import (
    CONTRACT_REGISTRY,
    AppointmentBooked,
    NeedMoreInfo,
    NeedsHumanEscalation,
    OutOfScope,
    PatientIdentified,
    RefillApproved,
    RefillPendingReview,
    SlotsOffered,
    TriageIntent,
)
from src.orchestration.orchestrator import TurnInput, run_turn
from src.orchestration.streaming import TurnContext, UsageAcc
from src.orchestration.triage_agent import TriageResult


def test_usage_acc_estimates_reasoning_tokens_from_streamed_chars():
    # Anthropic folds thinking into output_tokens and reports no reasoning count,
    # so we estimate it from the streamed thinking text (~4 chars/token).
    acc = UsageAcc()
    acc.add_reasoning_chars(40)
    assert acc.reasoning_tokens == 10
    acc.add_reasoning_chars(0)  # no-op
    assert acc.reasoning_tokens == 10


def _ctx() -> TurnContext:
    # model=None and no sink: no agent is ever built since the agents are mocked.
    return TurnContext(model=None, model_settings=None, event_sink=None)


def _fake(result):
    async def _impl(*args, **kwargs):
        return result, []  # (typed_output, empty updated history)

    return _impl


def _boom(*a, **k):
    raise AssertionError("this agent must NOT run in this scenario")


# ---------------------------------------------------------------------------
# Identification gate (no login)
# ---------------------------------------------------------------------------
async def test_unidentified_asks_for_id(monkeypatch):
    monkeypatch.setattr(
        orch, "process_identification_message", _fake(NeedMoreInfo(clarification_question="Your patient id?"))
    )
    monkeypatch.setattr(orch, "process_triage_message", _boom)

    out = await run_turn(TurnInput(message="hola"), _ctx())  # patient_id None

    assert out.response_text == "Your patient id?"
    assert out.patient_id is None  # still not identified


async def test_identification_sets_patient_id(monkeypatch):
    ident = PatientIdentified(patient_id="PAT-007", patient_reply="Found you! How can I help?")
    monkeypatch.setattr(orch, "process_identification_message", _fake(ident))
    monkeypatch.setattr(orch, "process_triage_message", _boom)  # not this turn

    out = await run_turn(TurnInput(message="soy PAT-007"), _ctx())

    assert out.patient_id == "PAT-007"
    assert out.response_text == "Found you! How can I help?"
    assert out.active_intent is None


async def test_identified_session_skips_identification(monkeypatch):
    monkeypatch.setattr(orch, "process_identification_message", _boom)
    monkeypatch.setattr(
        orch, "process_triage_message", _fake(NeedMoreInfo(clarification_question="How can I help?"))
    )

    out = await run_turn(TurnInput(message="hi", patient_id="PAT-001"), _ctx())

    assert out.response_text == "How can I help?"


# ---------------------------------------------------------------------------
# Triage + Sticky Routing + A2A handler (patient already identified)
# ---------------------------------------------------------------------------
async def test_triage_needs_more_info_keeps_lock_open(monkeypatch):
    monkeypatch.setattr(
        orch, "process_triage_message", _fake(NeedMoreInfo(clarification_question="Which clinic?"))
    )
    out = await run_turn(TurnInput(message="hi", patient_id="PAT-001"), _ctx())

    assert out.response_text == "Which clinic?"
    assert out.active_intent is None  # stays in triage next turn
    assert out.events == []


async def test_triage_escalation_returns_patient_reply(monkeypatch):
    esc = NeedsHumanEscalation(
        reason="chest pain",
        context_summary="urgency 5",
        patient_reply="Te estoy conectando con una enfermera ahora mismo.",
    )
    monkeypatch.setattr(orch, "process_triage_message", _fake(esc))
    out = await run_turn(TurnInput(message="dolor de pecho", patient_id="PAT-001"), _ctx())

    assert out.response_text == "Te estoy conectando con una enfermera ahora mismo."
    assert out.active_intent is None
    assert out.events == [esc]


async def test_first_turn_classifies_then_offers_slots_keeps_lock(monkeypatch):
    triage = TriageResult(
        intent=TriageIntent.SCHEDULING,
        urgency_level=2,
        extracted_symptoms=[],
        provider_specialty_needed="Cardiology",
    )
    slots = SlotsOffered(
        available_slots=["09:00", "11:30"],
        provider_id="7",
        patient_reply="Tengo estos horarios: 09:00, 11:30. Cual prefieres?",
    )
    monkeypatch.setattr(orch, "process_triage_message", _fake(triage))
    monkeypatch.setattr(orch, "process_scheduling_message", _fake(slots))

    out = await run_turn(TurnInput(message="cita cardiologia", patient_id="PAT-001"), _ctx())

    assert out.response_text == "Tengo estos horarios: 09:00, 11:30. Cual prefieres?"
    # SlotsOffered is NON-terminal: the lock stays so the patient can pick a slot.
    assert out.active_intent == TriageIntent.SCHEDULING
    assert out.events == []


async def test_slot_pick_books_and_releases_lock(monkeypatch):
    booked = AppointmentBooked(
        appointment_time="2026-07-01 08:30",
        provider_id="6",
        patient_reply="Tu cita quedo agendada para el 1 de julio a las 08:30.",
    )
    monkeypatch.setattr(orch, "process_scheduling_message", _fake(booked))

    out = await run_turn(
        TurnInput(
            message="la de las 8:30",
            patient_id="PAT-001",
            active_intent=TriageIntent.SCHEDULING,
        ),
        _ctx(),
    )

    assert "agendada" in out.response_text
    assert out.active_intent is None  # AppointmentBooked is terminal
    assert out.events == [booked]


async def test_sticky_routing_skips_triage_and_keeps_lock(monkeypatch):
    monkeypatch.setattr(orch, "process_triage_message", _boom)
    monkeypatch.setattr(
        orch,
        "process_refill_message",
        _fake(NeedMoreInfo(clarification_question="Which medication?")),
    )

    out = await run_turn(
        TurnInput(message="refill please", patient_id="PAT-001", active_intent=TriageIntent.REFILL),
        _ctx(),
    )

    assert out.response_text == "Which medication?"
    assert out.active_intent == TriageIntent.REFILL  # non-terminal keeps the lock


async def test_sticky_specialist_terminal_releases_lock(monkeypatch):
    approved = RefillApproved(
        medication="Lisinopril 10mg",
        refills_remaining=2,
        refill_request_id="55",
        patient_reply="Tu resurtido de Lisinopril fue aprobado.",
    )
    monkeypatch.setattr(orch, "process_refill_message", _fake(approved))

    out = await run_turn(
        TurnInput(message="la de lisinopril", patient_id="PAT-001", active_intent=TriageIntent.REFILL),
        _ctx(),
    )

    assert out.response_text == "Tu resurtido de Lisinopril fue aprobado."
    assert out.active_intent is None
    assert out.events == [approved]


async def test_refill_pending_review_terminal_releases_lock(monkeypatch):
    pending = RefillPendingReview(
        medication="Oxycodone 5mg",
        refill_request_id="REF-ABC123",
        reason="Controlled substance requires provider authorization.",
        is_controlled_substance=True,
        patient_reply="Tu resurtido esta pendiente de autorizacion del proveedor.",
    )
    monkeypatch.setattr(orch, "process_refill_message", _fake(pending))

    out = await run_turn(
        TurnInput(message="refill oxycodone", patient_id="PAT-001", active_intent=TriageIntent.REFILL),
        _ctx(),
    )

    assert "pendiente" in out.response_text
    assert out.active_intent is None
    assert out.events == [pending]


# ---------------------------------------------------------------------------
# Registry-backed dispatch (contract <-> handler drift guard)
# ---------------------------------------------------------------------------
def test_every_wired_intent_has_a_specialist_handler():
    handlers = orch._specialist_handlers()
    wired = {i for i, c in CONTRACT_REGISTRY.items() if c.output_type is not None}
    # OTHER (output_type=None) intentionally stays unwired -> small-talk fallback.
    assert set(handlers) == wired


# ---------------------------------------------------------------------------
# OutOfScope: a topic change releases the sticky lock and re-triages
# ---------------------------------------------------------------------------
async def test_out_of_scope_on_sticky_lock_retriages_same_message(monkeypatch):
    # Locked on REFILL, but the patient now asks for an appointment: the refill
    # agent signals OutOfScope -> lock released -> re-triage -> scheduling
    # specialist answers within the SAME turn.
    triage = TriageResult(
        intent=TriageIntent.SCHEDULING,
        urgency_level=2,
        extracted_symptoms=[],
        provider_specialty_needed="Cardiology",
    )
    slots = SlotsOffered(
        available_slots=["09:00"], provider_id="7", patient_reply="Tengo 09:00 disponible."
    )
    monkeypatch.setattr(
        orch, "process_refill_message", _fake(OutOfScope(reason="asked for an appointment"))
    )
    monkeypatch.setattr(orch, "process_triage_message", _fake(triage))
    monkeypatch.setattr(orch, "process_scheduling_message", _fake(slots))

    out = await run_turn(
        TurnInput(
            message="mejor quiero una cita con cardiologia",
            patient_id="PAT-001",
            active_intent=TriageIntent.REFILL,
        ),
        _ctx(),
    )

    assert out.response_text == "Tengo 09:00 disponible."
    assert out.active_intent == TriageIntent.SCHEDULING  # old lock released, new one on


async def test_out_of_scope_after_fresh_classification_falls_back(monkeypatch):
    # A freshly classified specialist answering OutOfScope must NOT bounce back to
    # triage (it would loop): warm fallback reply, lock released.
    triage = TriageResult(
        intent=TriageIntent.REFILL,
        urgency_level=1,
        extracted_symptoms=[],
        provider_specialty_needed="None",
    )
    monkeypatch.setattr(orch, "process_triage_message", _fake(triage))
    monkeypatch.setattr(orch, "process_refill_message", _fake(OutOfScope(reason="not a refill")))

    out = await run_turn(TurnInput(message="algo raro", patient_id="PAT-001"), _ctx())

    assert out.response_text == orch._SMALLTALK_OR_UNSUPPORTED_MESSAGE
    assert out.active_intent is None


async def test_out_of_scope_redirect_is_single_shot(monkeypatch):
    # sticky REFILL -> OutOfScope -> re-triage -> SCHEDULING also answers
    # OutOfScope: the second bounce is suppressed (no infinite loop).
    triage = TriageResult(
        intent=TriageIntent.SCHEDULING,
        urgency_level=1,
        extracted_symptoms=[],
        provider_specialty_needed="None",
    )
    monkeypatch.setattr(orch, "process_refill_message", _fake(OutOfScope(reason="topic change")))
    monkeypatch.setattr(orch, "process_triage_message", _fake(triage))
    monkeypatch.setattr(
        orch, "process_scheduling_message", _fake(OutOfScope(reason="still not mine"))
    )

    out = await run_turn(
        TurnInput(message="hmm", patient_id="PAT-001", active_intent=TriageIntent.REFILL),
        _ctx(),
    )

    assert out.response_text == orch._SMALLTALK_OR_UNSUPPORTED_MESSAGE
    assert out.active_intent is None


def test_identification_summary_condenses_pending_items():
    result = {
        "success": True,
        "pending_appointments": [
            {
                "detail_page_url": "https://ehr.example.com/appointments/A1/",
                "date": "2026-07-02",
                "start_time": "09:00",
                "doctor_name": "Dr. Strange",
                "specialty": "Neurology",
                "status": "SCHEDULED",
            }
        ],
        "pending_refill_requests": [
            {
                "detail_page_url": "https://ehr.example.com/refills/R1/",
                "medication": "Lisinopril 10mg",
                "status": "APPROVED",
                "authorization_status": "PENDING",
            }
        ],
        "pending_escalations": [
            {
                "escalation_id": "ESC-1",
                "initial_intent": "billing dispute",
                "detail_page_url": "https://ehr.example.com/escalations/E1/",
            }
        ],
    }
    summary = orch._identification_summary(result)
    assert len(summary["pending_appointments"]) == 1
    assert summary["pending_appointments"][0]["specialty"] == "Neurology"
    assert summary["pending_appointments"][0]["view_url"].endswith("/appointments/A1/")
    assert summary["pending_refills"][0]["medication"] == "Lisinopril 10mg"
    assert summary["has_escalation"] is True
    assert summary["pending_escalations"][0]["escalation_id"] == "ESC-1"


def test_identification_summary_empty_when_no_history():
    summary = orch._identification_summary({})
    assert summary == {
        "pending_appointments": [],
        "pending_refills": [],
        "pending_escalations": [],
        "has_escalation": False,
    }


async def test_other_intent_releases_lock_gracefully(monkeypatch):
    triage = TriageResult(
        intent=TriageIntent.OTHER,
        urgency_level=1,
        extracted_symptoms=[],
        provider_specialty_needed="None",
    )
    monkeypatch.setattr(orch, "process_triage_message", _fake(triage))

    out = await run_turn(TurnInput(message="hello there", patient_id="PAT-001"), _ctx())

    assert out.response_text == orch._SMALLTALK_OR_UNSUPPORTED_MESSAGE
    assert out.active_intent is None
    assert out.events == []
