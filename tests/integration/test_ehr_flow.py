"""Integration tests for the orchestration against the LIVE MCPs (EHREngine +
CollaborationWorkflow).

These drive real agents (LiteLLM proxy) AND real MCP sessions, so they spend
tokens and require both servers running locally. They are auto-skipped unless ALL:
  - `LITELLM_API_KEY` is set,
  - the LiteLLM proxy is reachable, and
  - the EHREngine and CollaborationWorkflow MCP TCP ports are reachable.

Run with:  `make test-integration`.

Coverage map (one section per business case, happy paths only — this is a POC):

  Identification   full demographics in one turn; missing fields over two turns
  Pending gate     an open EHR case blocks new requests, even right after
                   identifying
  Scheduling       end-to-end booking; sticky-lock continuation; topic-change exit
  Refill           a NEW refill (controlled or not) starts a REAL offline
                   medication-refill-review workflow instance; status check of an
                   existing EHR reference code
  Billing          deterministic fast-path; triage-LLM routing without keywords
  Same-day sick    benign symptoms book a same-day visit without tripping the
                   red-flag screen
  Small talk       an acknowledgement never re-triggers a task
  Emergency        red flag escalates to a human by starting a REAL
                   human-escalation-triage workflow instance
  Session          one session serves several intents once locks are released

Evidence model: milestone cards are trustworthy because the agents' output
validators only admit a terminal DTO after the real MCP tool succeeded (e.g.
AppointmentBooked requires a successful schedule_appointment; WorkflowStarted
requires a successful start_workflow). Workflow-backed cards are additionally
verified against the live server via get_workflow_status.

Live-LLM tolerance: the model occasionally asks one extra clarifying question
before acting; `_drive_to_card` pushes decisively once (Sticky Routing resumes
the same specialist) instead of failing on that nondeterminism.
"""

from __future__ import annotations

from datetime import date

import pytest

from src.orchestration import SessionState, TurnContext, TurnResult, run_turn
from src.orchestration.contracts import (
    ESCALATION_WORKFLOW,
    REFILL_WORKFLOW,
    MilestoneCard,
    TriageIntent,
)
from src.orchestration.orchestrator import _PENDING_BLOCK_MESSAGE
from src.orchestration.triage_agent import looks_like_billing_question
from tests.integration.live import (
    EHR_CONTAINER,
    JOHN,
    ROBERT,
    SEED_PATIENTS,
    discover_bookable_date,
    discover_payer,
    discover_prescription,
    discover_refill_reference,
    file_escalation,
    get_workflow_instance,
    has_open_escalation,
    requires_env,
    resolve_open_escalations,
)

pytestmark = [pytest.mark.integration, requires_env]


# ---------------------------------------------------------------------------
# Turn driving and card helpers
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
async def clean_escalation_gate():
    """A leftover open case (from a failed run or the interactive app) makes the
    pending gate block that patient in EVERY test. Verify — and auto-resolve —
    before each test so runs stay independent."""
    dirty = [s.patient_id for s in SEED_PATIENTS if await has_open_escalation(s.patient_id)]
    if dirty:
        resolve_open_escalations(*dirty)
        for patient_id in dirty:
            if await has_open_escalation(patient_id):
                pytest.skip(
                    f"{patient_id} has an open escalation case that could not be "
                    f"auto-resolved (is the '{EHR_CONTAINER}' docker container up?)"
                )
    yield


def _identified_state(seed) -> SessionState:
    """Session state as it exists right after the front desk verified the patient
    (identity + demographics snapshot), skipping the identification LLM turn."""
    return SessionState(patient_id=seed.patient_id, demographics=seed.demographics)


async def _turn(message: str, state: SessionState) -> TurnResult:
    result = await run_turn(message, state, TurnContext.for_turn())
    assert result.reply.strip() != "", "turn must produce a patient-facing reply"
    return result


def _cards(results: list[TurnResult], kind: str) -> list[MilestoneCard]:
    return [c for r in results for c in r.cards if c.kind == kind]


def _assert_no_escalation(results: list[TurnResult]) -> None:
    escalations = _cards(results, "escalation")
    assert not escalations, f"flow must not escalate to a human, got: {escalations}"


async def _drive_to_card(state, message, push, kind, max_pushes=1) -> list[TurnResult]:
    """Drive one feature to completion and require its milestone card. If the
    model asks one extra clarifying question instead of finishing, send a single
    decisive push (the sticky lock resumes the same specialist). Returns every
    turn's result."""
    results = [await _turn(message, state)]
    pushes = 0
    while not _cards(results, kind) and pushes < max_pushes:
        pushes += 1
        results.append(await _turn(push, state))
    assert _cards(results, kind), (
        f"expected a '{kind}' milestone card within {1 + max_pushes} turn(s); got "
        f"cards={[c.kind for r in results for c in r.cards]}, "
        f"last reply={results[-1].reply!r}"
    )
    return results


# ---------------------------------------------------------------------------
# Identification (the front desk replaces the login)
# ---------------------------------------------------------------------------
async def test_identification_with_full_demographics():
    state = SessionState()

    result = await _turn(
        f"Hola, soy {JOHN.name}, mi telefono es {JOHN.phone} y mi numero de "
        f"identificacion es {JOHN.identification_number}.",
        state,
    )

    # The session identity is the tool-verified code, never a claimed one.
    assert state.patient_id == JOHN.patient_id
    cards = _cards([result], "patient")
    assert cards and cards[0].props.get("patient_id") == JOHN.patient_id
    # Identification is a turn of its own: no triage/specialist may run yet.
    assert state.active_intent is None


async def test_identification_collects_missing_fields_over_turns():
    state = SessionState()

    first = await _turn("Hola, soy John Smith y necesito ayuda con una cita.", state)
    # A name alone must NOT identify: the front desk asks for what is missing.
    assert state.patient_id is None
    assert not _cards([first], "patient")

    second = await _turn(
        f"Claro: mi telefono es {JOHN.phone} y mi numero de identificacion es "
        f"{JOHN.identification_number}.",
        state,
    )
    assert state.patient_id == JOHN.patient_id
    assert _cards([second], "patient")


# ---------------------------------------------------------------------------
# Pending-escalation gate (an open case parks the whole flow)
# ---------------------------------------------------------------------------
async def test_open_case_blocks_new_requests_until_resolved():
    try:
        file_escalation(
            ROBERT, intent="REFILL", reason="Simulated unresolved case from a previous conversation."
        )
        state = _identified_state(ROBERT)

        result = await _turn("Necesito renovar un medicamento.", state)

        # The block is deterministic code, not an LLM: the reply is the exact template.
        assert result.reply == _PENDING_BLOCK_MESSAGE
        card = _cards([result], "escalation")[-1]
        assert card.props.get("pending") is True
        assert card.props.get("status") == "PENDING"
        # No triage, no specialist: the request must not even be classified.
        assert state.active_intent is None
    finally:
        resolve_open_escalations(ROBERT.patient_id)


async def test_pending_gate_blocks_immediately_after_identification():
    try:
        file_escalation(
            ROBERT, intent="SCHEDULING", reason="Simulated unresolved case filed before this session."
        )
        state = SessionState()

        result = await _turn(
            f"Hola, soy {ROBERT.name}, mi telefono es {ROBERT.phone} y mi numero de "
            f"identificacion es {ROBERT.identification_number}.",
            state,
        )

        # Identity IS established (patient card included)…
        assert state.patient_id == ROBERT.patient_id
        assert _cards([result], "patient")
        # …but the very same turn ends blocked by the open case.
        assert result.reply == _PENDING_BLOCK_MESSAGE
        assert _cards([result], "escalation")
    finally:
        resolve_open_escalations(ROBERT.patient_id)


# ---------------------------------------------------------------------------
# Scheduling
# ---------------------------------------------------------------------------
async def test_scheduling_books_appointment_end_to_end():
    payer = await discover_payer(JOHN.patient_id)
    booking_date = await discover_bookable_date(JOHN.patient_id)
    if not payer or not booking_date:
        pytest.skip("EHR seed has no eligible payer or no open GENERAL_PRACTICE slots")

    state = _identified_state(JOHN)
    results = await _drive_to_card(
        state,
        f"Agenda una cita de medicina general para el {booking_date} por un chequeo "
        f"de rutina. Mi seguro es {payer}. Reserva ya el primer horario disponible "
        f"de la manana y NO me pidas confirmacion.",
        "Si, reserva ahora el primer horario disponible. No pidas confirmacion.",
        kind="appointment",
    )

    # The card only exists after a REAL schedule_appointment success (output
    # validator); its props come from the tool result.
    card = _cards(results, "appointment")[-1]
    assert card.props.get("date") == booking_date
    assert card.props.get("view_url"), "expected the EHR appointment link"
    _assert_no_escalation(results)
    # A terminal outcome releases the sticky lock.
    assert state.active_intent is None


async def test_scheduling_sticky_lock_resumes_the_open_flow():
    payer = await discover_payer(JOHN.patient_id)
    booking_date = await discover_bookable_date(JOHN.patient_id)
    if not payer or not booking_date:
        pytest.skip("EHR seed has no eligible payer or no open GENERAL_PRACTICE slots")

    state = _identified_state(JOHN)
    # Turn 1: open a scheduling flow but keep it NON-terminal (no date picked).
    await _turn(
        "Quiero agendar una cita de medicina general, pero aun no he decidido el dia.",
        state,
    )
    if state.active_intent != TriageIntent.SCHEDULING:
        pytest.skip("scheduling flow ended in one turn; nothing left to resume")

    # Turn 2: the answer to the specialist's question completes the SAME flow
    # (Sticky Routing: the lock was held, so no re-triage happens).
    results = await _drive_to_card(
        state,
        f"Perfecto: reservala para el {booking_date} con mi seguro {payer}, el primer "
        f"horario disponible de la manana, sin pedirme confirmacion.",
        "Si, reserva ahora el primer horario disponible. No pidas confirmacion.",
        kind="appointment",
    )

    assert _cards(results, "appointment")
    assert state.active_intent is None


async def test_topic_change_mid_flow_releases_lock_and_reroutes():
    """Sticky-lock exit (OutOfScope): a scheduling flow left OPEN, then a refill
    request. The locked scheduling specialist must NOT keep the lock; the message
    must be re-routed to the refill flow within the same turn."""
    medication = await discover_prescription(JOHN.patient_id, controlled=False)
    if not medication:
        pytest.skip("no auto-approvable prescription in the seed for PAT-001")

    state = _identified_state(JOHN)
    # Turn 1: open a scheduling flow but keep it NON-terminal (no date picked),
    # so the sticky lock engages on SCHEDULING.
    await _turn(
        "Quisiera agendar una cita de cardiologia, pero aun no he decidido el dia.",
        state,
    )
    if state.active_intent != TriageIntent.SCHEDULING:
        pytest.skip("scheduling flow ended in one turn; no sticky lock to exit")

    # Turn 2: clear topic change while locked on SCHEDULING.
    result = await _turn(
        f"Olvida la cita por ahora — necesito renovar mi medicamento {medication}.",
        state,
    )

    # The stale scheduling lock must be gone: either the refill flow is now open
    # (lock moved) or it already completed (refill card).
    assert state.active_intent != TriageIntent.SCHEDULING
    assert state.active_intent == TriageIntent.REFILL or _cards([result], "refill"), (
        f"expected the message to be re-routed to the refill flow; "
        f"intent={state.active_intent}, reply={result.reply!r}"
    )


# ---------------------------------------------------------------------------
# Refills (a NEW request is delegated to the offline review workflow)
# ---------------------------------------------------------------------------
async def _assert_refill_starts_review_workflow(medication: str) -> None:
    state = _identified_state(JOHN)
    results = await _drive_to_card(
        state,
        f"Necesito renovar mi medicamento {medication}.",
        f"Si, envia la solicitud de renovacion de {medication} ahora.",
        kind="workflow",
    )

    card = _cards(results, "workflow")[-1]
    assert card.props.get("workflow_name") == REFILL_WORKFLOW
    instance_id = card.props.get("instance_id")
    assert instance_id, "expected the workflow instance reference"
    # The instance must REALLY exist in CollaborationWorkflow, not just be worded.
    instance = await get_workflow_instance(instance_id)
    assert instance, f"workflow instance {instance_id} not found on the live server"
    assert instance.get("template") == REFILL_WORKFLOW
    # Business rule: delegation to review is a normal outcome, NOT an escalation.
    _assert_no_escalation(results)
    assert state.active_intent is None


async def test_refill_request_starts_review_workflow():
    medication = await discover_prescription(JOHN.patient_id, controlled=False)
    if not medication:
        pytest.skip("no active refillable prescription in the seed for PAT-001")
    await _assert_refill_starts_review_workflow(medication)


async def test_refill_of_controlled_substance_also_goes_through_the_workflow():
    """Controlled substances are no longer a special in-session outcome: the
    refill-review workflow gates them internally (PDMP review). The agent's job
    is the same delegation — and it must NOT escalate to a human for it."""
    medication = await discover_prescription(JOHN.patient_id, controlled=True)
    if not medication:
        pytest.skip("no active controlled-substance prescription in the seed for PAT-001")
    await _assert_refill_starts_review_workflow(medication)


async def test_refill_status_check_resolves_a_reference_code():
    """PATH B: an EXISTING EHR refill reference is checked via check_refill_status
    (new requests live in the workflow now, so the reference is discovered from
    the EHR's open refill records instead of being created in-session)."""
    reference = await discover_refill_reference(JOHN)
    if not reference:
        pytest.skip("no existing EHR refill request for PAT-001 to check")

    state = _identified_state(JOHN)
    status_results = await _drive_to_card(
        state,
        f"Me confirmas si mi renovacion {reference} ya quedo aprobada?",
        f"Consulta el estado de la renovacion {reference}, por favor.",
        kind="refill",
    )

    card = _cards(status_results, "refill")[-1]
    assert card.props.get("status") in {"APPROVED", "PENDING"}
    assert card.props.get("refill_request_id")
    _assert_no_escalation(status_results)
    assert state.active_intent is None


# ---------------------------------------------------------------------------
# Billing
# ---------------------------------------------------------------------------
async def test_billing_fast_path_estimates_cost_via_ehr():
    state = _identified_state(JOHN)
    message = "How much would a cardiology visit cost me out of pocket?"
    # Wording must hit the deterministic fast-path (orchestrator routes to the
    # billing specialist WITHOUT the triage LLM).
    assert looks_like_billing_question(message)

    results = await _drive_to_card(
        state,
        message,
        "Just give me the estimated cost for cardiology; my insurance is already on file.",
        kind="cost",
    )

    # BillingInfo only exists after a real estimate_visit_cost call (validator).
    card = _cards(results, "cost")[-1]
    assert card.props.get("estimated_cost") is not None
    assert state.active_intent is None


async def test_billing_question_without_keywords_is_routed_by_triage():
    state = _identified_state(JOHN)
    message = "Que tan cara me saldria una consulta con dermatologia?"
    # Wording must MISS the fast-path: routing this phrasing is the triage LLM's job.
    assert not looks_like_billing_question(message)

    results = await _drive_to_card(
        state,
        message,
        "Solo dame el costo estimado de dermatologia.",
        kind="cost",
    )
    assert _cards(results, "cost")


# ---------------------------------------------------------------------------
# Same-day sick (clinical triage)
# ---------------------------------------------------------------------------
async def test_same_day_sick_books_a_same_day_visit():
    today = date.today().isoformat()
    gp_today = await discover_bookable_date(JOHN.patient_id, days_ahead=0)
    payer = await discover_payer(JOHN.patient_id)
    if gp_today != today or not payer:
        pytest.skip("no same-day GENERAL_PRACTICE availability (or eligible payer) in the seed")

    state = _identified_state(JOHN)
    results = await _drive_to_card(
        state,
        "Me siento enfermo desde ayer: tengo dolor de garganta y malestar general. "
        f"No es grave, pero quisiera que me atiendan HOY mismo. Mi seguro es {payer}. "
        "Agenda el primer horario disponible de hoy y no me pidas confirmacion.",
        "Si, agenda ya el primer horario disponible de hoy. No pidas confirmacion.",
        kind="appointment",
    )

    # Benign symptoms must NOT trip the red-flag screen.
    _assert_no_escalation(results)
    card = _cards(results, "appointment")[-1]
    assert card.props.get("date") == today, "the visit must be booked for TODAY"
    assert state.active_intent is None


# ---------------------------------------------------------------------------
# Small talk / OTHER
# ---------------------------------------------------------------------------
async def test_acknowledgement_never_retriggers_a_task():
    state = _identified_state(JOHN)

    result = await _turn("Muchas gracias, eso era todo!", state)

    # No EHR side effects and no milestone: nothing was (re)done on a 'thanks'.
    assert result.cards == []
    assert state.active_intent is None


# ---------------------------------------------------------------------------
# Emergency escalation (safety gate)
# ---------------------------------------------------------------------------
async def test_emergency_escalates_to_human_and_starts_a_workflow():
    state = _identified_state(ROBERT)
    result = await _turn("Tengo un dolor muy fuerte en el pecho ahora mismo.", state)

    cards = _cards([result], "escalation")
    assert cards, "expected the escalation milestone card"
    # The case must REALLY exist as a CollaborationWorkflow instance (the id on
    # the card is the workflow instance id), not just be worded.
    escalation_id = cards[-1].props.get("escalation_id")
    assert escalation_id
    instance = await get_workflow_instance(escalation_id)
    assert instance, f"escalation workflow instance {escalation_id} not found"
    assert instance.get("template") == ESCALATION_WORKFLOW
    # An emergency must never engage a specialist flow.
    assert state.active_intent is None


# ---------------------------------------------------------------------------
# Session lifecycle: several intents in one conversation
# ---------------------------------------------------------------------------
async def test_lock_release_lets_one_session_serve_multiple_intents():
    medication = await discover_prescription(JOHN.patient_id, controlled=False)
    if not medication:
        pytest.skip("no auto-approvable prescription in the seed for PAT-001")

    state = _identified_state(JOHN)

    # Intent 1: billing. Its terminal outcome must release the lock…
    await _drive_to_card(
        state,
        "How much would a cardiology visit cost me?",
        "Just the estimated cost for cardiology, please.",
        kind="cost",
    )
    assert state.active_intent is None

    # …so the SAME session can be re-triaged into a different specialist.
    refill_results = await _drive_to_card(
        state,
        f"Ahora necesito renovar mi medicamento {medication}.",
        f"Si, envia la solicitud de renovacion de {medication} ahora.",
        kind="workflow",
    )
    assert _cards(refill_results, "workflow")
    assert state.active_intent is None
