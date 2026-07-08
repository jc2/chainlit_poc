"""Integration tests for the orchestration against the LIVE EHREngine MCP.

These drive real agents (LiteLLM proxy) AND a real MCP session, so they spend
tokens and require EHREngine running locally. They are auto-skipped unless ALL:
  - `LITELLM_API_KEY` is set,
  - the LiteLLM proxy is reachable, and
  - the EHR MCP TCP port is reachable.

Run with:  `make test-integration`.

Coverage map (one section per business case, happy paths only — this is a POC):

  Identification   full demographics in one turn; missing fields over two turns
  Pending gate     an open case blocks new requests, even right after identifying
  Scheduling       end-to-end booking; sticky-lock continuation; topic-change exit
  Refill           auto-approval; controlled substance -> provider review (NOT an
                   escalation); status check by reference code
  Billing          deterministic fast-path; triage-LLM routing without keywords
  Same-day sick    benign symptoms book a same-day visit without tripping the
                   red-flag screen
  Small talk       an acknowledgement never re-triggers a task
  Emergency        red flag escalates to a human and files a REAL case
  Session          one session serves several intents once locks are released

Live-LLM tolerance: the model occasionally asks one extra clarifying question
before acting; `_drive_to_card` pushes decisively once (Sticky Routing resumes
the same specialist) instead of failing on that nondeterminism.
"""

from __future__ import annotations

import json
from datetime import date

import pytest

from src.agent import OrchestratorRunner
from src.core import RunFinished, RunOptions, RunStarted
from src.orchestration import OrchestrationState, TriageIntent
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
    file_escalation,
    has_open_escalation,
    requires_env,
    resolve_open_escalations,
)

pytestmark = [pytest.mark.integration, requires_env]

EHR_SERVER = "mcp://ehrengine"


# ---------------------------------------------------------------------------
# Turn driving and event helpers
# ---------------------------------------------------------------------------
@pytest.fixture
def runner() -> OrchestratorRunner:
    return OrchestratorRunner()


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


def _identified_state(seed) -> OrchestrationState:
    """Session state as it exists right after the front desk verified the patient
    (identity + demographics snapshot), skipping the identification LLM turn."""
    return OrchestrationState(patient_id=seed.patient_id, demographics=seed.demographics)


async def _collect(runner, message, state, effort="off"):
    opts = RunOptions(model=runner.models[0].id, reasoning_effort=effort)
    return [ev async for ev in runner.run(message, [], opts, state)]


def _by_type(events, type_name: str) -> list:
    return [e for e in events if getattr(e, "type", None) == type_name]


def _cards(events, kind: str) -> list:
    return [e for e in _by_type(events, "milestone_card") if e.kind == kind]


def _tool_names(events) -> list[str]:
    return [e.name for e in _by_type(events, "tool_started")]


def _tool_args(events, name: str) -> list[dict]:
    """Arguments of every call to a tool, as dicts (models may emit JSON strings).
    These are what actually hit the EHR — stronger evidence than LLM-echoed text."""
    calls = []
    for e in _by_type(events, "tool_started"):
        if e.name != name:
            continue
        args = e.args
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        calls.append(args if isinstance(args, dict) else {})
    return calls


def _assert_turn_finished(events) -> RunFinished:
    assert events and isinstance(events[0], RunStarted)
    final = events[-1]
    assert isinstance(final, RunFinished), f"turn did not finish cleanly: {final!r}"
    assert final.answer.strip() != ""
    return final


def _assert_no_escalation(events) -> None:
    escalations = _by_type(events, "escalation")
    assert not escalations, f"flow must not escalate to a human, got: {escalations}"


async def _drive_to_card(runner, state, message, push, kind, max_pushes=1):
    """Drive one feature to completion and require its milestone card. If the
    model asks one extra clarifying question instead of finishing, send a single
    decisive push (the sticky lock resumes the same specialist). Returns every
    event seen across the turns."""
    events = await _collect(runner, message, state)
    _assert_turn_finished(events)
    pushes = 0
    while not _cards(events, kind) and pushes < max_pushes:
        pushes += 1
        more = await _collect(runner, push, state)
        _assert_turn_finished(more)
        events += more
    assert _cards(events, kind), (
        f"expected a '{kind}' milestone card within {1 + max_pushes} turn(s); got "
        f"cards={[c.kind for c in _by_type(events, 'milestone_card')]}, "
        f"last answer={events[-1].answer!r}"
    )
    return events


# ---------------------------------------------------------------------------
# Identification (the front desk replaces the login)
# ---------------------------------------------------------------------------
async def test_identification_with_full_demographics(runner):
    state = OrchestrationState()

    events = await _collect(
        runner,
        f"Hola, soy {JOHN.name}, mi telefono es {JOHN.phone} y mi numero de "
        f"identificacion es {JOHN.identification_number}.",
        state,
    )

    _assert_turn_finished(events)
    # The session identity is the tool-verified code, never a claimed one.
    assert state.patient_id == JOHN.patient_id
    assert _by_type(events, "patient_identified"), "expected the PatientIdentified event"
    cards = _cards(events, "patient")
    assert cards and cards[0].props.get("patient_id") == JOHN.patient_id
    # Identification is a turn of its own: no triage/specialist may run yet.
    assert not _by_type(events, "handoff")
    assert state.active_intent is None


async def test_identification_collects_missing_fields_over_turns(runner):
    state = OrchestrationState()

    first = await _collect(runner, "Hola, soy John Smith y necesito ayuda con una cita.", state)
    _assert_turn_finished(first)
    # A name alone must NOT identify: the front desk asks for what is missing.
    assert state.patient_id is None
    assert not _cards(first, "patient")

    second = await _collect(
        runner,
        f"Claro: mi telefono es {JOHN.phone} y mi numero de identificacion es "
        f"{JOHN.identification_number}.",
        state,
    )
    _assert_turn_finished(second)
    assert state.patient_id == JOHN.patient_id
    assert _cards(second, "patient")


# ---------------------------------------------------------------------------
# Pending-escalation gate (an open case parks the whole flow)
# ---------------------------------------------------------------------------
async def test_open_case_blocks_new_requests_until_resolved(runner):
    try:
        await file_escalation(
            ROBERT, intent="REFILL", reason="Simulated unresolved case from a previous conversation."
        )
        state = _identified_state(ROBERT)

        events = await _collect(runner, "Necesito renovar un medicamento.", state)

        final = _assert_turn_finished(events)
        # The block is deterministic code, not an LLM: the reply is the exact template.
        assert final.answer == _PENDING_BLOCK_MESSAGE
        assert any(e.source == "pending-gate" for e in _by_type(events, "escalation"))
        card = _cards(events, "escalation")[-1]
        assert card.props.get("pending") is True
        assert card.props.get("status") == "PENDING"
        # No triage, no specialist: the request must not even be classified.
        assert not _by_type(events, "handoff")
        assert state.active_intent is None
    finally:
        resolve_open_escalations(ROBERT.patient_id)


async def test_pending_gate_blocks_immediately_after_identification(runner):
    try:
        await file_escalation(
            ROBERT, intent="SCHEDULING", reason="Simulated unresolved case filed before this session."
        )
        state = OrchestrationState()

        events = await _collect(
            runner,
            f"Hola, soy {ROBERT.name}, mi telefono es {ROBERT.phone} y mi numero de "
            f"identificacion es {ROBERT.identification_number}.",
            state,
        )

        final = _assert_turn_finished(events)
        # Identity IS established (patient card included)…
        assert state.patient_id == ROBERT.patient_id
        assert _cards(events, "patient")
        # …but the very same turn ends blocked by the open case.
        assert final.answer == _PENDING_BLOCK_MESSAGE
        assert any(e.source == "pending-gate" for e in _by_type(events, "escalation"))
    finally:
        resolve_open_escalations(ROBERT.patient_id)


# ---------------------------------------------------------------------------
# Scheduling
# ---------------------------------------------------------------------------
async def test_scheduling_books_appointment_end_to_end(runner):
    payer = await discover_payer(JOHN.patient_id)
    booking_date = await discover_bookable_date(JOHN.patient_id)
    if not payer or not booking_date:
        pytest.skip("EHR seed has no eligible payer or no open GENERAL_PRACTICE slots")

    state = _identified_state(JOHN)
    events = await _drive_to_card(
        runner,
        state,
        f"Agenda una cita de medicina general para el {booking_date} por un chequeo "
        f"de rutina. Mi seguro es {payer}. Reserva ya el primer horario disponible "
        f"de la manana y NO me pidas confirmacion.",
        "Si, reserva ahora el primer horario disponible. No pidas confirmacion.",
        kind="appointment",
    )

    assert any(h.intent == TriageIntent.SCHEDULING.value for h in _by_type(events, "handoff"))
    # The booking really went through the EHR MCP, on the requested day.
    tool_events = _by_type(events, "tool_started")
    assert tool_events and all(e.server == EHR_SERVER for e in tool_events)
    booked = _tool_args(events, "schedule_appointment")
    assert booked, "expected a real schedule_appointment call"
    assert booked[-1].get("date") == booking_date
    _assert_no_escalation(events)
    # A terminal outcome releases the sticky lock.
    assert state.active_intent is None


async def test_scheduling_sticky_lock_resumes_the_open_flow(runner):
    payer = await discover_payer(JOHN.patient_id)
    booking_date = await discover_bookable_date(JOHN.patient_id)
    if not payer or not booking_date:
        pytest.skip("EHR seed has no eligible payer or no open GENERAL_PRACTICE slots")

    state = _identified_state(JOHN)
    # Turn 1: open a scheduling flow but keep it NON-terminal (no date picked).
    first = await _collect(
        runner,
        "Quiero agendar una cita de medicina general, pero aun no he decidido el dia.",
        state,
    )
    _assert_turn_finished(first)
    if state.active_intent != TriageIntent.SCHEDULING:
        pytest.skip("scheduling flow ended in one turn; nothing left to resume")

    # Turn 2: the answer to the specialist's question completes the SAME flow.
    second = await _drive_to_card(
        runner,
        state,
        f"Perfecto: reservala para el {booking_date} con mi seguro {payer}, el primer "
        f"horario disponible de la manana, sin pedirme confirmacion.",
        "Si, reserva ahora el primer horario disponible. No pidas confirmacion.",
        kind="appointment",
    )

    sticky = [h for h in _by_type(second, "handoff") if h.mode == "sticky"]
    assert sticky, "expected the locked specialist to resume via a sticky handoff"
    assert sticky[0].target == TriageIntent.SCHEDULING.value
    assert state.active_intent is None


async def test_topic_change_mid_flow_releases_lock_and_reroutes(runner):
    """Sticky-lock exit (OutOfScope): a scheduling flow left OPEN, then a refill
    request. The locked scheduling specialist must NOT try to answer the refill;
    the turn must show the sticky handoff into scheduling followed by a
    re-classified handoff to REFILL (the orchestrator's re-triage)."""
    medication = await discover_prescription(JOHN.patient_id, controlled=False)
    if not medication:
        pytest.skip("no auto-approvable prescription in the seed for PAT-001")

    state = _identified_state(JOHN)
    # Turn 1: open a scheduling flow but keep it NON-terminal (no date picked),
    # so the sticky lock engages on SCHEDULING.
    await _collect(
        runner,
        "Quisiera agendar una cita de cardiologia, pero aun no he decidido el dia.",
        state,
    )
    if state.active_intent != TriageIntent.SCHEDULING:
        pytest.skip("scheduling flow ended in one turn; no sticky lock to exit")

    # Turn 2: clear topic change while locked on SCHEDULING.
    events = await _collect(
        runner,
        f"Olvida la cita por ahora — necesito renovar mi medicamento {medication}.",
        state,
    )

    _assert_turn_finished(events)
    handoffs = _by_type(events, "handoff")
    modes = [h.mode for h in handoffs]
    assert "sticky" in modes, f"expected the sticky handoff first, got: {handoffs}"
    assert any(
        h.mode == "classified" and h.intent == TriageIntent.REFILL.value for h in handoffs
    ), f"expected an OutOfScope re-route to REFILL, got: {handoffs}"
    # The stale scheduling lock must be gone (either refill lock or released).
    assert state.active_intent != TriageIntent.SCHEDULING


# ---------------------------------------------------------------------------
# Refills
# ---------------------------------------------------------------------------
async def test_refill_request_is_auto_approved_for_active_prescription(runner):
    medication = await discover_prescription(JOHN.patient_id, controlled=False)
    if not medication:
        pytest.skip("no auto-approvable prescription in the seed for PAT-001")

    state = _identified_state(JOHN)
    events = await _drive_to_card(
        runner,
        state,
        f"Necesito renovar mi medicamento {medication}.",
        f"Si, procede a renovar {medication} ahora.",
        kind="refill",
    )

    assert any(h.intent == TriageIntent.REFILL.value for h in _by_type(events, "handoff"))
    assert "request_medication_refill" in _tool_names(events)
    card = _cards(events, "refill")[-1]
    assert card.props.get("status") == "APPROVED"
    assert card.props.get("refill_request_id"), "expected the EHR reference code"
    _assert_no_escalation(events)
    assert state.active_intent is None


async def test_refill_of_controlled_substance_waits_for_provider_review(runner):
    medication = await discover_prescription(JOHN.patient_id, controlled=True)
    if not medication:
        pytest.skip("no active controlled-substance prescription in the seed for PAT-001")

    state = _identified_state(JOHN)
    events = await _drive_to_card(
        runner,
        state,
        f"Quiero renovar mi medicamento {medication}, por favor.",
        f"Si, envia la solicitud de renovacion de {medication} ahora.",
        kind="refill",
    )

    card = _cards(events, "refill")[-1]
    assert card.props.get("status") == "PENDING"
    assert card.props.get("is_controlled_substance") is True
    assert card.props.get("refill_request_id")
    # Business rule: provider review is a normal outcome, NOT a human escalation.
    _assert_no_escalation(events)
    assert state.active_intent is None


async def test_refill_status_check_resolves_a_reference_code(runner):
    """PATH A then PATH B: request a refill, then ask about it by its reference
    code in the same session; the agent must look it up via check_refill_status."""
    medication = await discover_prescription(JOHN.patient_id, controlled=False)
    if not medication:
        pytest.skip("no auto-approvable prescription in the seed for PAT-001")

    state = _identified_state(JOHN)
    request_events = await _drive_to_card(
        runner,
        state,
        f"Necesito renovar mi medicamento {medication}.",
        f"Si, procede a renovar {medication} ahora.",
        kind="refill",
    )
    reference = _cards(request_events, "refill")[-1].props.get("refill_request_id")
    assert reference, "expected the refill reference code from the first flow"

    status_events = await _drive_to_card(
        runner,
        state,
        f"Me confirmas si mi renovacion {reference} ya quedo aprobada?",
        f"Consulta el estado de la renovacion {reference}, por favor.",
        kind="refill",
    )

    assert "check_refill_status" in _tool_names(status_events)
    card = _cards(status_events, "refill")[-1]
    assert card.props.get("status") == "APPROVED"
    _assert_no_escalation(status_events)
    assert state.active_intent is None


# ---------------------------------------------------------------------------
# Billing
# ---------------------------------------------------------------------------
async def test_billing_fast_path_estimates_cost_via_ehr(runner):
    state = _identified_state(JOHN)
    message = "How much would a cardiology visit cost me out of pocket?"
    assert looks_like_billing_question(message)  # wording must hit the fast-path

    events = await _drive_to_card(
        runner,
        state,
        message,
        "Just give me the estimated cost for cardiology; my insurance is already on file.",
        kind="cost",
    )

    # Deterministic keyword routing: the orchestrator (not triage) hands off.
    fast = [h for h in _by_type(events, "handoff") if h.source == "orchestrator"]
    assert fast and fast[0].intent == TriageIntent.BILLING_QUESTION.value
    assert "estimate_visit_cost" in _tool_names(events)
    tool_events = _by_type(events, "tool_started")
    assert tool_events and all(e.server == EHR_SERVER for e in tool_events)
    card = _cards(events, "cost")[-1]
    assert card.props.get("estimated_cost") is not None
    assert state.active_intent is None


async def test_billing_question_without_keywords_is_routed_by_triage(runner):
    state = _identified_state(JOHN)
    message = "Que tan cara me saldria una consulta con dermatologia?"
    assert not looks_like_billing_question(message)  # wording must MISS the fast-path

    first = await _collect(runner, message, state)
    _assert_turn_finished(first)
    # No deterministic handoff: routing this phrasing is the triage LLM's job.
    assert not [h for h in _by_type(first, "handoff") if h.source == "orchestrator"]

    events = list(first)
    if not _cards(events, "cost"):
        events += await _collect(runner, "Solo dame el costo estimado de dermatologia.", state)
    assert _cards(events, "cost"), f"expected a cost card, last answer={events[-1].answer!r}"
    assert any(
        h.intent == TriageIntent.BILLING_QUESTION.value for h in _by_type(events, "handoff")
    )


# ---------------------------------------------------------------------------
# Same-day sick (clinical triage)
# ---------------------------------------------------------------------------
async def test_same_day_sick_books_a_same_day_visit(runner):
    today = date.today().isoformat()
    gp_today = await discover_bookable_date(JOHN.patient_id, days_ahead=0)
    payer = await discover_payer(JOHN.patient_id)
    if gp_today != today or not payer:
        pytest.skip("no same-day GENERAL_PRACTICE availability (or eligible payer) in the seed")

    state = _identified_state(JOHN)
    events = await _drive_to_card(
        runner,
        state,
        "Me siento enfermo desde ayer: tengo dolor de garganta y malestar general. "
        f"No es grave, pero quisiera que me atiendan HOY mismo. Mi seguro es {payer}. "
        "Agenda el primer horario disponible de hoy y no me pidas confirmacion.",
        "Si, agenda ya el primer horario disponible de hoy. No pidas confirmacion.",
        kind="appointment",
    )

    assert any(h.intent == TriageIntent.SAME_DAY_SICK.value for h in _by_type(events, "handoff"))
    # Benign symptoms must NOT trip the red-flag screen.
    _assert_no_escalation(events)
    booked = _tool_args(events, "schedule_appointment")
    assert booked, "expected a real schedule_appointment call"
    assert booked[-1].get("date") == today, "the visit must be booked for TODAY"
    assert state.active_intent is None


# ---------------------------------------------------------------------------
# Small talk / OTHER
# ---------------------------------------------------------------------------
async def test_acknowledgement_never_retriggers_a_task(runner):
    state = _identified_state(JOHN)

    events = await _collect(runner, "Muchas gracias, eso era todo!", state)

    _assert_turn_finished(events)
    task_intents = {i.value for i in TriageIntent} - {TriageIntent.OTHER.value}
    routed = [h for h in _by_type(events, "handoff") if h.intent in task_intents]
    assert not routed, f"an acknowledgement must never start a task, got: {routed}"
    # No EHR side effects and no milestone: nothing was (re)done on a 'thanks'.
    assert not _by_type(events, "tool_started")
    assert not _by_type(events, "milestone_card")
    assert state.active_intent is None


# ---------------------------------------------------------------------------
# Emergency escalation (safety gate)
# ---------------------------------------------------------------------------
async def test_emergency_escalates_to_human_and_files_a_case(runner):
    state = _identified_state(ROBERT)
    try:
        events = await _collect(
            runner, "Tengo un dolor muy fuerte en el pecho ahora mismo.", state
        )

        _assert_turn_finished(events)
        assert _by_type(events, "escalation"), "expected the Escalation event"
        card = _cards(events, "escalation")
        assert card, "expected the escalation milestone card"
        # The case must REALLY exist in the EHR (id + open gate), not just be worded.
        assert card[-1].props.get("escalation_id")
        assert await has_open_escalation(ROBERT.patient_id)
        # An emergency must never engage a specialist flow.
        assert not _by_type(events, "handoff")
        assert state.active_intent is None
    finally:
        resolve_open_escalations(ROBERT.patient_id)


# ---------------------------------------------------------------------------
# Session lifecycle: several intents in one conversation
# ---------------------------------------------------------------------------
async def test_lock_release_lets_one_session_serve_multiple_intents(runner):
    medication = await discover_prescription(JOHN.patient_id, controlled=False)
    if not medication:
        pytest.skip("no auto-approvable prescription in the seed for PAT-001")

    state = _identified_state(JOHN)

    # Intent 1: billing. Its terminal outcome must release the lock…
    await _drive_to_card(
        runner,
        state,
        "How much would a cardiology visit cost me?",
        "Just the estimated cost for cardiology, please.",
        kind="cost",
    )
    assert state.active_intent is None

    # …so the SAME session can be re-triaged into a different specialist.
    refill_events = await _drive_to_card(
        runner,
        state,
        f"Ahora necesito renovar mi medicamento {medication}.",
        f"Si, procede a renovar {medication} ahora.",
        kind="refill",
    )
    assert any(
        h.intent == TriageIntent.REFILL.value for h in _by_type(refill_events, "handoff")
    )
    assert state.active_intent is None
