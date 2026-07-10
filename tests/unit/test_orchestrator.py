"""Unit tests for the deterministic orchestrator: identification, Sticky Routing
and the A2A handler.

The agents (identification, triage, specialists) are monkeypatched to return typed
DTOs directly, so these tests run with NO LLM and NO MCP. They exercise the pure
control flow: the identity gate, how the lock engages/releases, and how each DTO
maps to the patient-facing reply + milestone cards.
"""

from __future__ import annotations

import src.orchestration.orchestrator as orch
from src.orchestration.agent_common import TurnContext
from src.orchestration.contracts import (
    MCP_TOOLS,
    AppointmentBooked,
    NeedMoreInfo,
    NeedsHumanEscalation,
    OutOfScope,
    PatientIdentified,
    RefillApproved,
    RefillPendingReview,
    SlotsOffered,
    TriageIntent,
    WorkflowStarted,
)
from src.orchestration.orchestrator import SessionState, run_turn
from src.orchestration.triage_agent import TriageResult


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

    state = SessionState()  # patient_id None
    result = await run_turn("hola", state, TurnContext())

    assert result.reply == "Your patient id?"
    assert state.patient_id is None  # still not identified


async def test_identification_sets_patient_id(monkeypatch):
    ident = PatientIdentified(patient_id="PAT-007", patient_reply="Found you! How can I help?")
    monkeypatch.setattr(orch, "process_identification_message", _fake(ident))
    monkeypatch.setattr(orch, "process_triage_message", _boom)  # not this turn

    state = SessionState()
    result = await run_turn("soy PAT-007", state, TurnContext())

    assert state.patient_id == "PAT-007"
    assert result.reply == "Found you! How can I help?"
    assert state.active_intent is None
    # Identification produces the patient milestone card.
    assert [c.kind for c in result.cards] == ["patient"]
    assert result.cards[0].props["patient_id"] == "PAT-007"


async def test_identified_session_skips_identification(monkeypatch):
    monkeypatch.setattr(orch, "process_identification_message", _boom)
    monkeypatch.setattr(
        orch, "process_triage_message", _fake(NeedMoreInfo(clarification_question="How can I help?"))
    )

    result = await run_turn("hi", SessionState(patient_id="PAT-001"), TurnContext())

    assert result.reply == "How can I help?"


# ---------------------------------------------------------------------------
# Triage + Sticky Routing + A2A handler (patient already identified)
# ---------------------------------------------------------------------------
async def test_triage_needs_more_info_keeps_lock_open(monkeypatch):
    monkeypatch.setattr(
        orch, "process_triage_message", _fake(NeedMoreInfo(clarification_question="Which clinic?"))
    )
    state = SessionState(patient_id="PAT-001")
    result = await run_turn("hi", state, TurnContext())

    assert result.reply == "Which clinic?"
    assert state.active_intent is None  # stays in triage next turn
    assert result.cards == []


async def test_triage_escalation_returns_patient_reply(monkeypatch):
    esc = NeedsHumanEscalation(
        reason="chest pain",
        context_summary="urgency 5",
        patient_reply="Te estoy conectando con una enfermera ahora mismo.",
    )
    monkeypatch.setattr(orch, "process_triage_message", _fake(esc))
    state = SessionState(patient_id="PAT-001")
    result = await run_turn("dolor de pecho", state, TurnContext())

    assert result.reply == "Te estoy conectando con una enfermera ahora mismo."
    assert state.active_intent is None
    assert [c.kind for c in result.cards] == ["escalation"]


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

    state = SessionState(patient_id="PAT-001")
    result = await run_turn("cita cardiologia", state, TurnContext())

    assert result.reply == "Tengo estos horarios: 09:00, 11:30. Cual prefieres?"
    # SlotsOffered is NON-terminal: the lock stays so the patient can pick a slot.
    assert state.active_intent == TriageIntent.SCHEDULING
    assert result.cards == []


async def test_slot_pick_books_and_releases_lock(monkeypatch):
    booked = AppointmentBooked(
        appointment_time="2026-07-01 08:30",
        provider_id="6",
        patient_reply="Tu cita quedo agendada para el 1 de julio a las 08:30.",
    )
    monkeypatch.setattr(orch, "process_scheduling_message", _fake(booked))

    state = SessionState(patient_id="PAT-001", active_intent=TriageIntent.SCHEDULING)
    result = await run_turn("la de las 8:30", state, TurnContext())

    assert "agendada" in result.reply
    assert state.active_intent is None  # AppointmentBooked is terminal
    assert [c.kind for c in result.cards] == ["appointment"]


async def test_sticky_routing_skips_triage_and_keeps_lock(monkeypatch):
    monkeypatch.setattr(orch, "process_triage_message", _boom)
    monkeypatch.setattr(
        orch,
        "process_refill_message",
        _fake(NeedMoreInfo(clarification_question="Which medication?")),
    )

    state = SessionState(patient_id="PAT-001", active_intent=TriageIntent.REFILL)
    result = await run_turn("refill please", state, TurnContext())

    assert result.reply == "Which medication?"
    assert state.active_intent == TriageIntent.REFILL  # non-terminal keeps the lock


async def test_sticky_specialist_terminal_releases_lock(monkeypatch):
    approved = RefillApproved(
        medication="Lisinopril 10mg",
        refills_remaining=2,
        refill_request_id="55",
        patient_reply="Tu resurtido de Lisinopril fue aprobado.",
    )
    monkeypatch.setattr(orch, "process_refill_message", _fake(approved))

    state = SessionState(patient_id="PAT-001", active_intent=TriageIntent.REFILL)
    result = await run_turn("la de lisinopril", state, TurnContext())

    assert result.reply == "Tu resurtido de Lisinopril fue aprobado."
    assert state.active_intent is None
    assert [c.kind for c in result.cards] == ["refill"]
    assert result.cards[0].props["status"] == "APPROVED"


async def test_workflow_started_terminal_releases_lock_and_emits_card(monkeypatch):
    # A NEW refill request is delegated to the offline medication-refill-review
    # workflow: terminal outcome, workflow card, lock released.
    started = WorkflowStarted(
        workflow_name="medication-refill-review",
        instance_id="7",
        label="refill Lisinopril",
        summary="Refill of Lisinopril 10mg delegated for pharmacist review.",
        patient_reply="Tu solicitud quedo en revision. Tu referencia es la #7.",
    )
    monkeypatch.setattr(orch, "process_refill_message", _fake(started))

    state = SessionState(patient_id="PAT-001", active_intent=TriageIntent.REFILL)
    result = await run_turn("renueva mi lisinopril", state, TurnContext())

    assert result.reply == "Tu solicitud quedo en revision. Tu referencia es la #7."
    assert state.active_intent is None  # WorkflowStarted is terminal
    assert [c.kind for c in result.cards] == ["workflow"]
    assert result.cards[0].props["workflow_name"] == "medication-refill-review"
    assert result.cards[0].props["instance_id"] == "7"


async def test_other_task_routes_to_collaboration_specialist(monkeypatch):
    # A genuine request no EHR specialist covers lands on the collaboration
    # specialist, which delegates it as an offline workflow instance.
    triage = TriageResult(
        intent=TriageIntent.OTHER_TASK,
        urgency_level=1,
        extracted_symptoms=[],
        provider_specialty_needed="None",
    )
    started = WorkflowStarted(
        workflow_name="records-request",
        instance_id="12",
        summary="Medical records request delegated to the back office.",
        patient_reply="Listo: tu solicitud fue enviada al equipo. Referencia #12.",
    )
    monkeypatch.setattr(orch, "process_triage_message", _fake(triage))
    monkeypatch.setattr(orch, "process_collaboration_message", _fake(started))

    state = SessionState(patient_id="PAT-001")
    result = await run_turn("necesito una copia de mi historia clinica", state, TurnContext())

    assert result.reply.startswith("Listo")
    assert state.active_intent is None
    assert [c.kind for c in result.cards] == ["workflow"]


async def test_refill_pending_review_terminal_releases_lock(monkeypatch):
    pending = RefillPendingReview(
        medication="Oxycodone 5mg",
        refill_request_id="REF-ABC123",
        reason="Controlled substance requires provider authorization.",
        is_controlled_substance=True,
        patient_reply="Tu resurtido esta pendiente de autorizacion del proveedor.",
    )
    monkeypatch.setattr(orch, "process_refill_message", _fake(pending))

    state = SessionState(patient_id="PAT-001", active_intent=TriageIntent.REFILL)
    result = await run_turn("refill oxycodone", state, TurnContext())

    assert "pendiente" in result.reply
    assert state.active_intent is None
    assert [c.kind for c in result.cards] == ["refill"]
    assert result.cards[0].props["status"] == "PENDING"


# ---------------------------------------------------------------------------
# Registry-backed dispatch (contract <-> handler drift guard)
# ---------------------------------------------------------------------------
def test_every_wired_intent_has_a_specialist_handler():
    # OTHER has no MCP_TOOLS entry on purpose -> small-talk fallback.
    assert set(orch._specialist_handlers()) == set(MCP_TOOLS)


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

    state = SessionState(patient_id="PAT-001", active_intent=TriageIntent.REFILL)
    result = await run_turn("mejor quiero una cita con cardiologia", state, TurnContext())

    assert result.reply == "Tengo 09:00 disponible."
    assert state.active_intent == TriageIntent.SCHEDULING  # old lock released, new one on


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

    state = SessionState(patient_id="PAT-001")
    result = await run_turn("algo raro", state, TurnContext())

    assert result.reply == orch._SMALLTALK_OR_UNSUPPORTED_MESSAGE
    assert state.active_intent is None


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

    state = SessionState(patient_id="PAT-001", active_intent=TriageIntent.REFILL)
    result = await run_turn("hmm", state, TurnContext())

    assert result.reply == orch._SMALLTALK_OR_UNSUPPORTED_MESSAGE
    assert state.active_intent is None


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

    state = SessionState(patient_id="PAT-001")
    result = await run_turn("hello there", state, TurnContext())

    assert result.reply == orch._SMALLTALK_OR_UNSUPPORTED_MESSAGE
    assert state.active_intent is None
    assert result.cards == []
