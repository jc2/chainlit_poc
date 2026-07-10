"""Inbound Router and Orchestrator (A2A pattern & Sticky Routing).

Deterministic Python (NOT an LLM): decides who handles a turn and interprets the
structured results. **Why not an LLM router?** Cheaper, testable, no routing
hallucinations. The LLMs only do NLU + tool use inside their bounded role.

Key patterns:
1. Identification first: there is no login. While the session has no patient_id,
   the front-desk Identification agent runs until the patient identifies.
2. Sticky Routing: once a specialist is invoked, the session "sticks" to it until
   it emits a terminal state -- or signals ``OutOfScope`` (a topic change), which
   releases the lock and re-triages the same message.
3. Context Isolation: identification, triage and specialist keep SEPARATE
   histories; none sees the others' transcript.
4. A2A: the orchestrator never parses raw strings -- it branches on the TYPE of
   the structured Pydantic output, and returns the agent's ``patient_reply`` (in
   the patient's language) instead of hardcoded templates.

A turn is ``run_turn(message, state, ctx)``: it mutates the caller's
``SessionState`` in place and returns a ``TurnResult`` (reply + milestone cards).
Everything else (routing decisions, agent runs, MCP calls) is traced in Logfire.

New to the repo? docs/walkthrough.md narrates this module's control flow
step by step (life of a turn, sticky routing, handoff guarantees).
"""

from __future__ import annotations

import json
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import logfire
from pydantic import BaseModel, Field
from pydantic_ai.messages import ToolReturnPart

from src.config import get_settings
from src.orchestration.agent_common import (
    TurnContext,
    call_ehr_tool,
    coerce_dict,
    is_retryable,
    start_workflow_instance,
)
from src.orchestration.contracts import (
    ESCALATION_WORKFLOW,
    AppointmentBooked,
    BillingInfo,
    MilestoneCard,
    NeedMoreInfo,
    NeedsHumanEscalation,
    OutOfScope,
    PatientIdentified,
    RefillApproved,
    RefillDenied,
    RefillPendingReview,
    SchedulingFailed,
    SlotsOffered,
    TriageIntent,
    WorkflowStarted,
)
from src.orchestration.identification_agent import process_identification_message
from src.orchestration.specialists import (
    process_billing_message,
    process_clinical_triage_message,
    process_collaboration_message,
    process_refill_message,
    process_scheduling_message,
)
from src.orchestration.triage_agent import (
    TriageResult,
    looks_like_billing_question,
    process_triage_message,
)


def _ehr_url(path: str) -> str:
    """Make an EHR-relative ``view_url`` (e.g. '/appointments/<id>/') absolute so
    the in-card link opens the EHR web app, not the Chainlit host."""
    if not path:
        return ""
    if path.startswith("http://") or path.startswith("https://"):
        return path
    parsed = urlparse(get_settings().ehr_mcp_url)
    return f"{parsed.scheme}://{parsed.netloc}{path}"

# Bilingual block message shown when an identified patient already has an open
# escalation case: deterministic code can't know the patient's language, so we
# mirror the front-desk greeting and keep it short.
_PENDING_BLOCK_MESSAGE = (
    "Tienes un caso abierto que nuestro equipo ya esta revisando. Para no duplicar "
    "esfuerzos, no puedo continuar con nuevas solicitudes hasta que se resuelva. "
    "Puedes ver el estado de tu caso en el enlace de arriba.\n\n"
    "You already have an open case our team is reviewing. To avoid duplicates, I "
    "can't take new requests until it's resolved. You can track it in the link above."
)

# Friendly bilingual reply when an unexpected runtime error forces a human handoff.
_RUNTIME_ESCALATION_MESSAGE = (
    "Lo siento, tuve un problema tecnico y no pude completar tu solicitud. Ya la "
    "escale a una persona de nuestro equipo, que dara seguimiento. Puedes ver tu "
    "caso en el enlace de arriba.\n\n"
    "Sorry, I hit a technical problem and couldn't finish your request. I've "
    "escalated it to a member of our team who will follow up. You can track your "
    "case in the link above."
)

# Reply for a TRANSIENT failure (provider overloaded / timeout) that survived the
# automatic retries: ask the patient to retry instead of filing a human case for
# what is just an infrastructure blip. The sticky lock is kept so they can resume.
_RUNTIME_TRANSIENT_MESSAGE = (
    "Ahora mismo tenemos mucha demanda y no pude completar tu solicitud. Por favor "
    "intentalo de nuevo en unos momentos.\n\n"
    "We're experiencing high demand right now and I couldn't complete your request. "
    "Please try again in a few moments."
)

# Reply for OTHER intent: small talk / acknowledgements ("gracias") or a request
# we don't support. Warm and bilingual; importantly it does NOT re-trigger a task.
_SMALLTALK_OR_UNSUPPORTED_MESSAGE = (
    "Con gusto. Si necesitas algo mas -agendar una cita, renovar un medicamento, "
    "dudas de cobertura o costos, o una consulta para hoy- aqui estoy.\n\n"
    "Happy to help. If you need anything else -booking an appointment, a refill, "
    "coverage or cost questions, or a same-day visit- I'm here."
)


class SessionState(BaseModel):
    """The ONE mutable per-conversation state the UI persists between turns:
    the (initially unknown) patient identity, the Sticky-Routing lock, the three
    isolated Pydantic AI histories (Context Isolation) and the demographics
    snapshot captured at identification."""

    patient_id: Optional[str] = None
    active_intent: Optional[TriageIntent] = None
    id_history: List[Any] = Field(default_factory=list)
    triage_history: List[Any] = Field(default_factory=list)
    specialist_history: List[Any] = Field(default_factory=list)
    # Demographic snapshot (reported_name, phone, identification_number) captured
    # at identification; used to file a human escalation deterministically when no
    # agent is in the loop (tool-less triage / a runtime failure).
    demographics: Dict[str, str] = Field(default_factory=dict)


class TurnResult(BaseModel):
    """What one turn hands back to the UI: the patient-facing reply plus any
    milestone cards produced along the way."""

    reply: str
    cards: List[MilestoneCard] = Field(default_factory=list)


async def run_turn(message: str, state: SessionState, ctx: TurnContext) -> TurnResult:
    """Main entry point for one conversation turn.

    1. If unidentified -> run the front-desk Identification step and return.
    2. Otherwise: no active intent -> Triage classifies; active intent -> straight
       to the locked specialist (Sticky Routing).
    Mutates ``state`` in place; any exception is turned into a human escalation
    (or a retry request when the failure is transient).
    """
    with logfire.span(
        "turn", patient_id=state.patient_id,
        active_intent=state.active_intent.value if state.active_intent else None,
        # Chat-session id (also propagated to every child span via Logfire
        # baggage in the UI layer) so one conversation groups in Logfire.
        session_id=ctx.session_id or None,
    ):
        try:
            reply = await _drive_turn(message, state, ctx)
        except Exception as exc:  # noqa: BLE001 - escalate instead of crashing the turn
            reply = await _handle_runtime_error(state, ctx, exc)
        logfire.info(
            "turn done: intent={intent} reply={reply}",
            intent=state.active_intent.value if state.active_intent else None,
            reply=reply[:120],
        )
    return TurnResult(reply=reply, cards=ctx.cards)


async def _drive_turn(message: str, state: SessionState, ctx: TurnContext) -> str:
    """Core routing for one turn (identification -> pending gate -> triage/specialist).

    Returns the patient-facing reply. Any exception propagates to ``run_turn``'s
    handler, which files a human escalation instead of crashing the turn.
    """
    # ---- Step 0: Identification (no login) ----
    if state.patient_id is None:
        logfire.info("stage: identification (no patient_id yet)")
        reply = await _identify(state, message, ctx)
        # Remember the demographics the front desk collected (even on a failed
        # match) so a later deterministic escalation can name the patient.
        _capture_demographics(state)
        if state.patient_id is not None:
            block = await _check_pending(state, ctx)
            if block is not None:
                return block
        return reply

    # Already identified: if there is an open escalation case, block the flow
    # before doing anything else (no new requests until a human resolves it).
    block = await _check_pending(state, ctx)
    if block is not None:
        return block

    if state.active_intent is None:
        # ---- No lock: classify (billing fast-path or triage) and dispatch ----
        return await _classify_and_dispatch(state, message, ctx)

    # ---- Sticky Routing: a specialist already owns this session ----
    logfire.info("stage: sticky routing -> {intent}", intent=state.active_intent.value)
    # allow_redirect: only a lock inherited from a PREVIOUS turn can be stale, so
    # only sticky turns may bounce an OutOfScope message back for re-triage.
    return await _route_to_specialist(state, message, ctx, allow_redirect=True)


async def _classify_and_dispatch(state: SessionState, message: str, ctx: TurnContext) -> str:
    """Route an un-locked patient message: billing fast-path or the Triage agent,
    then hand off to the classified specialist. Returns the patient-facing reply."""
    if looks_like_billing_question(message):
        logfire.info("stage: billing fast-path (cost/coverage keywords)")
        state.active_intent = TriageIntent.BILLING_QUESTION
        return await _route_to_specialist(state, message, ctx)

    logfire.info("stage: triage (no active lock)")
    result, state.triage_history = await process_triage_message(
        patient_id=state.patient_id,
        message=message,
        message_history=state.triage_history,
        ctx=ctx,
        profile=ctx.profile(state.patient_id),
    )

    if isinstance(result, NeedMoreInfo):
        return result.clarification_question
    if isinstance(result, NeedsHumanEscalation):
        return await _handle_escalation(state, ctx, result, source="triage")
    if isinstance(result, TriageResult):
        logfire.info(
            "triage classified intent={intent} urgency={urgency}",
            intent=result.intent.value,
            urgency=result.urgency_level,
        )
        state.active_intent = result.intent
        # Programmatic hand-off (Context Seeding): distilled routing context,
        # NOT the triage transcript.
        transition_message = (
            f"System: Patient's intent classified as {result.intent.value}. "
            f"Context: symptoms={result.extracted_symptoms}, "
            f"urgency={result.urgency_level}, "
            f"specialty={result.provider_specialty_needed}. "
            f"Patient's original message: '{message}'"
        )
        return await _route_to_specialist(state, transition_message, ctx)
    return "..."


async def _identify(state: SessionState, message: str, ctx: TurnContext) -> str:
    """Run the front-desk identification step. Sets state.patient_id on success."""
    result, state.id_history = await process_identification_message(
        message=message, message_history=state.id_history, ctx=ctx
    )

    if isinstance(result, PatientIdentified):
        state.patient_id = result.patient_id
        logfire.info("patient identified as {patient_id}", patient_id=result.patient_id)
        # Surface the patient's pending items (appointments, refills, open
        # escalations) the identify_patient tool returned, straight in the card.
        summary = _identification_summary(_extract_identify_result(state.id_history))
        ctx.add_card(
            "patient",
            patient_id=result.patient_id,
            patient_name=result.patient_name,
            **summary,
        )
        return result.patient_reply
    if isinstance(result, NeedsHumanEscalation):
        # Capture demographics now so a deterministic fallback (if the agent
        # didn't file the case) can still name the patient.
        _capture_demographics(state)
        return await _handle_escalation(state, ctx, result, source="identification")
    if isinstance(result, NeedMoreInfo):
        return result.clarification_question
    return "..."


# A specialist handler: (patient_id, message, history, ctx, profile) -> (DTO, history).
SpecialistHandler = Callable[..., Awaitable[Tuple[Any, List[Any]]]]


def _specialist_handlers() -> Dict[TriageIntent, SpecialistHandler]:
    """intent -> ``process_*`` handler, the dispatch side of ``MCP_TOOLS``.

    Built at CALL time (not import time) so the handler names resolve against the
    module globals — tests monkeypatch ``orch.process_*`` and must keep working.
    A contract test asserts this map covers every intent MCP_TOOLS wires.
    """
    return {
        TriageIntent.SCHEDULING: process_scheduling_message,
        TriageIntent.REFILL: process_refill_message,
        TriageIntent.BILLING_QUESTION: process_billing_message,
        TriageIntent.SAME_DAY_SICK: process_clinical_triage_message,
        TriageIntent.OTHER_TASK: process_collaboration_message,
    }


async def _route_to_specialist(
    state: SessionState,
    message: str,
    ctx: TurnContext,
    allow_redirect: bool = False,
) -> str:
    """Dispatch to the specialist that owns active_intent, then interpret its
    typed result (A2A Universal Handler): non-terminal keeps the lock; terminal
    releases it and emits a milestone card; OutOfScope releases it and — on sticky
    turns — re-triages the message. Returns the agent's patient-facing reply."""
    intent = state.active_intent
    logfire.info("dispatch -> specialist for {intent}", intent=intent.value if intent else None)

    # ----- (A) Dispatch: intent -> specialist (registry-backed map) -----
    handler = _specialist_handlers().get(intent) if intent is not None else None
    if handler is None:
        # Intent has a contract but no wired specialist (e.g. OTHER: small talk,
        # acknowledgements like "gracias", or an unsupported request). Release the
        # lock so the patient isn't trapped in a dead flow, and reply warmly without
        # re-triggering any task.
        state.active_intent = None
        state.specialist_history = []
        return _SMALLTALK_OR_UNSUPPORTED_MESSAGE

    result, state.specialist_history = await handler(
        state.patient_id, message, state.specialist_history, ctx, ctx.profile(state.patient_id)
    )

    logfire.info(
        "specialist[{intent}] -> {result}",
        intent=intent.value,
        result=type(result).__name__,
    )

    # ----- (B) A2A Universal Handler -----
    # Topic change: the message belongs to a different flow. Release the lock and
    # re-triage the SAME message so the patient lands with the right specialist
    # this very turn. Only sticky turns may redirect (a freshly classified intent
    # bouncing straight back would loop), and only once per turn.
    if isinstance(result, OutOfScope):
        logfire.info("specialist[{intent}] out of scope: {reason}", intent=intent.value, reason=result.reason)
        state.active_intent = None
        state.specialist_history = []
        if not allow_redirect:
            return _SMALLTALK_OR_UNSUPPORTED_MESSAGE
        return await _classify_and_dispatch(state, message, ctx)

    # Non-terminal: hand the reply back, KEEP the lock (and the specialist's
    # history) so the multi-turn flow continues in the same agent.
    if isinstance(result, NeedMoreInfo):
        return result.clarification_question
    if isinstance(result, SlotsOffered):
        # The patient still has to pick a slot; the scheduling agent's history
        # already holds the offered slots, so "the 8:30 one" resumes here.
        return result.patient_reply
    if isinstance(result, NeedsHumanEscalation):
        state.active_intent = None
        state.specialist_history = []
        return await _handle_escalation(
            state, ctx, result, source=intent.value if intent else "specialist", intent=intent
        )

    # Terminal: release the lock, emit a milestone card, and return the reply.
    state.active_intent = None
    state.specialist_history = []

    if isinstance(result, AppointmentBooked):
        ctx.add_card(
            "appointment",
            patient_id=state.patient_id,
            doctor_name=result.doctor_name,
            specialty=result.specialty,
            date=result.date or result.appointment_time,
            time=result.time,
            provider_id=result.provider_id,
            view_url=_ehr_url(result.view_url),
        )
    elif isinstance(result, RefillApproved):
        ctx.add_card(
            "refill",
            patient_id=state.patient_id,
            medication=result.medication,
            refills_remaining=result.refills_remaining,
            refill_request_id=result.refill_request_id,
            view_url=_ehr_url(result.view_url),
            status="APPROVED",
        )
    elif isinstance(result, RefillPendingReview):
        ctx.add_card(
            "refill",
            patient_id=state.patient_id,
            medication=result.medication,
            refill_request_id=result.refill_request_id,
            view_url=_ehr_url(result.view_url),
            status="PENDING",
            reason=result.reason,
            is_controlled_substance=result.is_controlled_substance,
        )
    elif isinstance(result, BillingInfo):
        ctx.add_card(
            "cost",
            patient_id=state.patient_id,
            estimated_cost=result.estimated_cost,
            currency=result.currency,
            specialty=result.specialty,
            coverage_details=result.coverage_details,
        )
    elif isinstance(result, WorkflowStarted):
        ctx.add_card(
            "workflow",
            patient_id=state.patient_id,
            workflow_name=result.workflow_name,
            instance_id=result.instance_id,
            label=result.label,
            summary=result.summary,
        )

    if isinstance(
        result,
        (
            AppointmentBooked,
            SchedulingFailed,
            RefillApproved,
            RefillPendingReview,
            RefillDenied,
            BillingInfo,
            WorkflowStarted,
        ),
    ):
        return result.patient_reply

    return "Done."


# -------------------------------------------------------------------------
# Human escalation: demographics capture, deterministic filing & cards
# -------------------------------------------------------------------------
# identify_patient args -> the reported_* fields woven into the escalation
# workflow's escalation_context bundle.
_IDENTIFY_ARG_MAP = {
    "name": "reported_name",
    "phone_number": "reported_phone",
    "identification_number": "reported_identification_number",
}


def _extract_identify_result(messages: List[Any]) -> Dict[str, Any]:
    """Pull the latest successful identify_patient tool result from a history, so
    the orchestrator can surface the patient's pending items in the card."""
    found: Dict[str, Any] = {}
    for m in messages:
        for part in getattr(m, "parts", []):
            if (
                isinstance(part, ToolReturnPart)
                and part.tool_name == "identify_patient"
            ):
                data = coerce_dict(getattr(part, "content", None))
                if isinstance(data, dict) and data.get("success"):
                    found = data  # keep the latest successful lookup
    return found


def _identification_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    """Condense an identify_patient result into compact card props: pending
    appointments, pending refills, and whether a human escalation is open."""
    appointments = result.get("pending_appointments") or []
    refills = result.get("pending_refill_requests") or []
    escalations = result.get("pending_escalations") or []

    def _appt(a: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "date": a.get("date", ""),
            "start_time": a.get("start_time", ""),
            "doctor_name": a.get("doctor_name", ""),
            "specialty": a.get("specialty", ""),
            "status": a.get("status", ""),
            "view_url": _ehr_url(a.get("detail_page_url", "")),
        }

    def _refill(r: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "medication": r.get("medication", ""),
            "status": r.get("status", ""),
            "authorization_status": r.get("authorization_status", ""),
            "view_url": _ehr_url(r.get("detail_page_url", "")),
        }

    def _esc(e: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "escalation_id": e.get("escalation_id", ""),
            "initial_intent": e.get("initial_intent", ""),
            "view_url": _ehr_url(e.get("detail_page_url", "")),
        }

    return {
        "pending_appointments": [_appt(a) for a in appointments],
        "pending_refills": [_refill(r) for r in refills],
        "pending_escalations": [_esc(e) for e in escalations],
        "has_escalation": bool(escalations),
    }


def _extract_demographics(messages: List[Any]) -> Dict[str, str]:
    """Pull the latest identify_patient tool-call args from a message history and
    map them to the reported_* demographics fields (best effort)."""
    found: Dict[str, str] = {}
    for m in messages:
        for part in getattr(m, "parts", []):
            if (
                getattr(part, "part_kind", None) == "tool-call"
                and getattr(part, "tool_name", None) == "identify_patient"
            ):
                args = getattr(part, "args", None)
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (ValueError, TypeError):
                        args = None
                if isinstance(args, dict):
                    mapped = {
                        dest: str(args[src])
                        for src, dest in _IDENTIFY_ARG_MAP.items()
                        if args.get(src)
                    }
                    if mapped:
                        found = mapped  # keep the latest non-empty call
    return found


def _capture_demographics(state: SessionState) -> None:
    """Merge demographics found in the identification history into the state."""
    captured = _extract_demographics(state.id_history)
    if captured:
        state.demographics = {**state.demographics, **captured}


def _demographics_for(state: SessionState) -> Dict[str, str]:
    """Best snapshot of the patient's demographics for an escalation: the live
    identification history, overlaid with anything already persisted."""
    merged = dict(_extract_demographics(state.id_history))
    merged.update({k: v for k, v in (state.demographics or {}).items() if v})
    return merged


async def _file_escalation(
    state: SessionState,
    *,
    reason: str,
    context_summary: str,
    intent: Optional[TriageIntent],
    source: str,
) -> tuple[str, str]:
    """Deterministically file a human escalation by starting a CollaborationWorkflow
    '{human-escalation-triage}' instance (the EHR has no escalation tool). Returns
    ``(view_url, escalation_id)`` — view_url is always empty (offline cases have no
    public page); escalation_id is the workflow instance id. Raises if the MCP
    call fails."""
    demo = _demographics_for(state)
    initial_intent = (intent.value if intent else source) or "unknown"
    escalation_context = (
        f"Patient identity: name={demo.get('reported_name') or 'unknown'}, "
        f"phone={demo.get('reported_phone') or 'unknown'}, "
        f"identification_number={demo.get('reported_identification_number') or 'unknown'}, "
        f"patient_code={state.patient_id or 'unknown'}.\n"
        f"Initial intent: {initial_intent}.\n"
        f"Failure: {reason or 'The assistant could not complete the request.'}\n"
        f"What happened: {context_summary or 'No further notes.'}\n"
        f"Filed deterministically by the orchestrator (source={source}); no agent "
        "was able to complete the escalation in-session."
    )
    logfire.info("filing human escalation deterministically (source={source})", source=source)
    instance = await start_workflow_instance(
        ESCALATION_WORKFLOW,
        {"escalation_context": escalation_context},
        label=f"escalation: {initial_intent} ({state.patient_id or 'unidentified'})",
    )
    return "", str(instance.get("instance_id") or "")


def _add_escalation_card(
    state: SessionState,
    ctx: TurnContext,
    *,
    view_url: str,
    escalation_id: str,
    reason: str = "",
    intent: Optional[TriageIntent] = None,
    status: str = "NEW",
    pending: bool = False,
) -> None:
    ctx.add_card(
        "escalation",
        patient_id=state.patient_id,
        view_url=_ehr_url(view_url),
        escalation_id=escalation_id,
        reason=reason,
        initial_intent=intent.value if intent else "",
        status=status,
        pending=pending,
    )


async def _handle_escalation(
    state: SessionState,
    ctx: TurnContext,
    result: NeedsHumanEscalation,
    source: str,
    intent: Optional[TriageIntent] = None,
) -> str:
    """Centralized NeedsHumanEscalation handling: ensure the case really exists
    as a CollaborationWorkflow instance (agent-driven, with a deterministic
    fallback for the tool-less triage) and show the card."""
    logfire.warn(
        "escalation to human (source={source}): {reason}", source=source, reason=result.reason
    )
    view_url = result.view_url or ""
    escalation_id = result.escalation_id or ""
    if not escalation_id:
        # The agent didn't (or couldn't) start the workflow -> do it ourselves
        # (best effort; still show the card even if the case could not be created).
        try:
            view_url, escalation_id = await _file_escalation(
                state,
                reason=result.reason,
                context_summary=result.context_summary,
                intent=intent,
                source=source,
            )
        except Exception as exc:  # noqa: BLE001 - best effort fallback
            logfire.warn("deterministic escalation workflow start failed: {error}", error=str(exc))
    _add_escalation_card(
        state, ctx, view_url=view_url, escalation_id=escalation_id,
        reason=result.reason, intent=intent,
    )
    return result.patient_reply


async def _handle_runtime_error(state: SessionState, ctx: TurnContext, exc: Exception) -> str:
    """Handle a runtime failure after the in-agent retries are exhausted.

    Transient provider blips (overloaded/timeout/rate-limit) are NOT a reason to
    file a human case: ask the patient to retry and keep any sticky lock so the
    flow resumes. Genuine failures escalate to a human (deterministic filing +
    card); if even that filing fails, re-raise so the UI surfaces the error.
    """
    if is_retryable(exc):
        logfire.warn("transient error; asking patient to retry: {error}", error=str(exc))
        return _RUNTIME_TRANSIENT_MESSAGE

    logfire.exception("run_turn failed, escalating to human: {error}", error=str(exc))
    view_url, escalation_id = await _file_escalation(
        state,
        reason=f"Unexpected technical error: {exc}",
        context_summary="The assistant crashed mid-turn before completing the request.",
        intent=state.active_intent,
        source="system",
    )
    _add_escalation_card(
        state,
        ctx,
        view_url=view_url,
        escalation_id=escalation_id,
        reason=f"Unexpected technical error: {exc}",
        intent=state.active_intent,
    )
    return _RUNTIME_ESCALATION_MESSAGE


async def _check_pending(state: SessionState, ctx: TurnContext) -> Optional[str]:
    """If the identified patient already has an open escalation case, block the
    flow: drop any sticky lock, show the card, and return a message. Returns
    None when there is no open case (or the check could not be performed)."""
    if not state.patient_id:
        return None
    try:
        result = await call_ehr_tool(
            "check_pending_escalation", {"patient_id": state.patient_id}, state.patient_id
        )
    except Exception as exc:  # noqa: BLE001 - never block the patient on a check failure
        logfire.warn("check_pending_escalation failed: {error}", error=str(exc))
        return None

    if not isinstance(result, dict) or not result.get("has_pending"):
        return None

    cases = result.get("cases") or []
    case = cases[0] if cases else {}
    logfire.info(
        "pending escalation gate: {count} open case(s) for {patient_id}",
        count=result.get("pending_count", len(cases)),
        patient_id=state.patient_id,
    )
    # End the flow: drop any sticky lock so the patient isn't trapped mid-specialist.
    state.active_intent = None
    state.specialist_history = []
    _add_escalation_card(
        state,
        ctx,
        view_url=case.get("detail_page_url") or case.get("view_url", ""),
        escalation_id=case.get("escalation_id", ""),
        reason=case.get("initial_intent", ""),
        status="PENDING",
        pending=True,
    )
    return _PENDING_BLOCK_MESSAGE
