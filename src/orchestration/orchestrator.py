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
5. Stateless / Serializable: a turn is a pure function of `TurnInput` -> a
   `TurnOutput`; histories travel as serialized `bytes` so the caller persists the
   state between turns.

Ported from jc2/health-tech, minus the RPM branch, plus the identification step.
"""

from __future__ import annotations

import json
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from pydantic import BaseModel, Field
from pydantic_ai.messages import ModelMessagesTypeAdapter, ToolReturnPart

from src.config import get_settings
from src.core import Escalation, Handoff, MilestoneCard
from src.core import PatientIdentified as PatientIdentifiedEvent
from src.orchestration.context_assembler import build_patient_profile
from src.orchestration.contracts import (
    AppointmentBooked,
    BillingInfo,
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
)
from src.orchestration.identification_agent import process_identification_message
from src.orchestration.mcp import call_ehr_tool
from src.orchestration.resilience import is_retryable
from src.orchestration.specialists import (
    process_billing_message,
    process_clinical_triage_message,
    process_refill_message,
    process_scheduling_message,
)
from src.logging_setup import get_logger
from src.orchestration.streaming import TurnContext
from src.orchestration.tool_results import coerce_dict
from src.orchestration.triage_agent import (
    TriageResult,
    looks_like_billing_question,
    process_triage_message,
)

log = get_logger(__name__)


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


class OrchestrationState(BaseModel):
    """Mutable per-conversation state the caller (UI) persists between turns.

    Externalized memory: the (initially unknown) patient identity, the Sticky
    Routing lock and the three isolated histories (Pydantic AI logs as bytes).
    """

    patient_id: Optional[str] = None
    active_intent: Optional[TriageIntent] = None
    id_history_bytes: bytes = b"[]"
    triage_history_bytes: bytes = b"[]"
    specialist_history_bytes: bytes = b"[]"
    # Demographic snapshot (reported_name, phone, identification_number) captured at identification.
    demographics: Dict[str, str] = Field(
        default_factory=dict,
        description="Demographic snapshot containing keys like reported_name, phone, identification_number.",
    )


class TurnInput(BaseModel):
    message: str
    # None => the patient has not identified yet (run the Identification step).
    patient_id: Optional[str] = None
    # Three SEPARATE histories => Context Isolation.
    id_history_bytes: bytes = b"[]"
    triage_history_bytes: bytes = b"[]"
    specialist_history_bytes: bytes = b"[]"
    # The Sticky Routing "lock". If set, skip triage and go to the owning specialist.
    active_intent: Optional[TriageIntent] = None
    # Demographic snapshot (reported_name/phone/identification_number) captured at
    # identification; used to file a human escalation deterministically when no
    # agent is in the loop (tool-less triage / a runtime failure).
    demographics: Dict[str, str] = Field(default_factory=dict)

    @classmethod
    def from_state(cls, message: str, state: OrchestrationState) -> "TurnInput":
        """Hydrate a turn request from the persisted conversation state -- the ONE
        place that maps OrchestrationState -> TurnInput (they share field names)."""
        return cls(message=message, **state.model_dump())


class TurnOutput(BaseModel):
    response_text: str
    patient_id: Optional[str] = None
    id_history_bytes: bytes = b"[]"
    triage_history_bytes: bytes = b"[]"
    specialist_history_bytes: bytes = b"[]"
    active_intent: Optional[TriageIntent] = None
    demographics: Dict[str, str] = Field(default_factory=dict)
    # Terminal structured outcomes for the caller to act on out-of-band.
    events: List[BaseModel] = []

    def apply_to(self, state: OrchestrationState) -> None:
        """Persist this turn's results into the caller's conversation state -- the
        ONE place that maps TurnOutput -> OrchestrationState."""
        state.patient_id = self.patient_id
        state.active_intent = self.active_intent
        state.id_history_bytes = self.id_history_bytes
        state.triage_history_bytes = self.triage_history_bytes
        state.specialist_history_bytes = self.specialist_history_bytes
        state.demographics = self.demographics


class FlowState(BaseModel):
    """Internal mutable working state for a single turn (hydrated from TurnInput)."""

    patient_id: Optional[str] = None
    active_intent: Optional[TriageIntent] = None
    id_history: List[Any] = []
    triage_history: List[Any] = []
    specialist_history: List[Any] = []
    demographics: Dict[str, str] = Field(default_factory=dict)
    events: List[BaseModel] = []

    @classmethod
    def from_turn_input(cls, dto: TurnInput) -> "FlowState":
        """Decode the wire-format histories into live message lists for the turn."""
        return cls(
            patient_id=dto.patient_id,
            active_intent=dto.active_intent,
            id_history=ModelMessagesTypeAdapter.validate_json(dto.id_history_bytes),
            triage_history=ModelMessagesTypeAdapter.validate_json(
                dto.triage_history_bytes
            ),
            specialist_history=ModelMessagesTypeAdapter.validate_json(
                dto.specialist_history_bytes
            ),
            demographics=dict(dto.demographics),
        )

    def to_turn_output(self, response_text: str) -> TurnOutput:
        """Re-encode the (possibly mutated) turn state into the wire format."""
        return TurnOutput(
            response_text=response_text,
            patient_id=self.patient_id,
            id_history_bytes=ModelMessagesTypeAdapter.dump_json(self.id_history),
            triage_history_bytes=ModelMessagesTypeAdapter.dump_json(self.triage_history),
            specialist_history_bytes=ModelMessagesTypeAdapter.dump_json(
                self.specialist_history
            ),
            demographics=self.demographics,
            active_intent=self.active_intent,
            events=self.events,
        )


async def run_turn(input_dto: TurnInput, ctx: TurnContext) -> TurnOutput:
    """Main entry point: a serializable unit of work.

    1. If unidentified -> run the front-desk Identification step and return.
    2. Otherwise: no active intent -> Triage classifies; active intent -> straight
       to the locked specialist (Sticky Routing).
    3. Re-serialize the resulting state into a TurnOutput for the caller.
    """
    state = FlowState.from_turn_input(input_dto)

    log.info(
        "TURN start | patient_id=%s | active_intent=%s | msg=%r",
        state.patient_id,
        state.active_intent.value if state.active_intent else None,
        input_dto.message[:120],
    )

    try:
        response_text = await _drive_turn(state, input_dto, ctx)
    except Exception as exc:  # noqa: BLE001 - escalate instead of crashing the turn
        response_text = await _handle_runtime_error(state, ctx, exc)

    log.info(
        "TURN end | patient_id=%s | active_intent=%s | reply=%r",
        state.patient_id,
        state.active_intent.value if state.active_intent else None,
        response_text[:120],
    )
    return state.to_turn_output(response_text)


async def _drive_turn(state: FlowState, input_dto: TurnInput, ctx: TurnContext) -> str:
    """Core routing for one turn (identification -> pending gate -> triage/specialist).

    Returns the patient-facing reply. Any exception propagates to ``run_turn``'s
    handler, which files a human escalation instead of crashing the turn.
    """
    # ---- Step 0: Identification (no login) ----
    if state.patient_id is None:
        log.info("STAGE=identification (no patient_id yet)")
        response_text = await _identify(state, input_dto.message, ctx)
        # Remember the demographics the front desk collected (even on a failed
        # match) so a later deterministic escalation can name the patient.
        _capture_demographics(state)
        if state.patient_id is not None:
            block = await _check_pending(state, ctx)
            if block is not None:
                return block
        log.info("TURN end | stage=identification | patient_id=%s", state.patient_id)
        return response_text

    # Already identified: if there is an open escalation case, block the flow
    # before doing anything else (no new requests until a human resolves it).
    block = await _check_pending(state, ctx)
    if block is not None:
        return block

    # Context Assembler: build the trusted patient snapshot fresh each turn,
    # carrying the rolling conversation transcript (memory) for the prompts.
    profile = await build_patient_profile(
        state.patient_id, ctx.recent_transcript, ctx.current_datetime, ctx.current_date
    )

    if state.active_intent is None:
        # ---- No lock: classify (billing fast-path or triage) and dispatch ----
        return await _classify_and_dispatch(state, input_dto.message, profile, ctx)

    # ---- Sticky Routing: a specialist already owns this session ----
    log.info("STAGE=sticky-routing | locked_intent=%s", state.active_intent.value)
    await ctx.emit(
        Handoff(
            source="patient",
            target=state.active_intent.value,
            intent=state.active_intent.value,
            mode="sticky",
            context=input_dto.message,
            patient_id=state.patient_id,
        )
    )
    # allow_redirect: only a lock inherited from a PREVIOUS turn can be stale, so
    # only sticky turns may bounce an OutOfScope message back for re-triage.
    return await _route_to_specialist(
        state, profile, input_dto.message, ctx, allow_redirect=True
    )


async def _classify_and_dispatch(
    state: FlowState, message: str, profile: Any, ctx: TurnContext
) -> str:
    """Route an un-locked patient message: billing fast-path or the Triage agent,
    then hand off to the classified specialist. Returns the patient-facing reply."""
    if looks_like_billing_question(message):
        log.info("STAGE=billing-fast-path (cost/coverage keywords)")
        state.active_intent = TriageIntent.BILLING_QUESTION
        await ctx.emit(
            Handoff(
                source="orchestrator",
                target=TriageIntent.BILLING_QUESTION.value,
                intent=TriageIntent.BILLING_QUESTION.value,
                mode="classified",
                context=message,
                patient_id=state.patient_id,
            )
        )
        return await _route_to_specialist(state, profile, message, ctx)

    log.info("STAGE=triage (no active lock)")
    result, new_history = await process_triage_message(
        patient_id=state.patient_id,
        message=message,
        message_history=state.triage_history,
        ctx=ctx,
        profile=profile,
    )
    state.triage_history = new_history
    log.info("triage -> %s", type(result).__name__)

    if isinstance(result, NeedMoreInfo):
        return result.clarification_question
    if isinstance(result, NeedsHumanEscalation):
        return await _handle_escalation(state, ctx, result, source="triage")
    if isinstance(result, TriageResult):
        log.info(
            "triage classified intent=%s urgency=%s",
            result.intent.value,
            result.urgency_level,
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
        await ctx.emit(
            Handoff(
                source="triage",
                target=result.intent.value,
                intent=result.intent.value,
                mode="classified",
                context=transition_message,
                patient_id=state.patient_id,
            )
        )
        return await _route_to_specialist(state, profile, transition_message, ctx)
    return "..."


async def _identify(state: FlowState, message: str, ctx: TurnContext) -> str:
    """Run the front-desk identification step. Sets state.patient_id on success."""
    result, new_history = await process_identification_message(
        message=message, message_history=state.id_history, ctx=ctx
    )
    state.id_history = new_history
    log.info("identification -> %s", type(result).__name__)

    if isinstance(result, PatientIdentified):
        state.patient_id = result.patient_id
        log.info("patient identified as %s", result.patient_id)
        await ctx.emit(PatientIdentifiedEvent(patient_id=result.patient_id))
        # Surface the patient's pending items (appointments, refills, open
        # escalations) the identify_patient tool returned, straight in the card.
        summary = _identification_summary(_extract_identify_result(state.id_history))
        await ctx.emit(
            MilestoneCard(
                kind="patient",
                props={
                    "patient_id": result.patient_id,
                    "patient_name": result.patient_name,
                    **summary,
                },
            )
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
    """intent -> ``process_*`` handler, the dispatch side of CONTRACT_REGISTRY.

    Built at CALL time (not import time) so the handler names resolve against the
    module globals — tests monkeypatch ``orch.process_*`` and must keep working.
    A contract test asserts this map covers every intent the registry wires.
    """
    return {
        TriageIntent.SCHEDULING: process_scheduling_message,
        TriageIntent.REFILL: process_refill_message,
        TriageIntent.BILLING_QUESTION: process_billing_message,
        TriageIntent.SAME_DAY_SICK: process_clinical_triage_message,
    }


async def _route_to_specialist(
    state: FlowState,
    profile: Any,
    message: str,
    ctx: TurnContext,
    allow_redirect: bool = False,
) -> str:
    """Dispatch to the specialist that owns active_intent, then interpret its
    typed result (A2A Universal Handler): non-terminal keeps the lock; terminal
    releases it and records the event; OutOfScope releases it and — on sticky
    turns — re-triages the message. Returns the agent's patient-facing reply."""
    intent = state.active_intent
    log.info("dispatch -> specialist for intent=%s", intent.value if intent else None)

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

    result, new_history = await handler(
        state.patient_id, message, state.specialist_history, ctx, profile
    )
    state.specialist_history = new_history

    log.info("specialist[%s] -> %s", intent.value, type(result).__name__)

    # ----- (B) A2A Universal Handler -----
    # Topic change: the message belongs to a different flow. Release the lock and
    # re-triage the SAME message so the patient lands with the right specialist
    # this very turn. Only sticky turns may redirect (a freshly classified intent
    # bouncing straight back would loop), and only once per turn.
    if isinstance(result, OutOfScope):
        log.info("specialist[%s] OUT OF SCOPE: %s", intent.value, result.reason)
        state.active_intent = None
        state.specialist_history = []
        if not allow_redirect:
            return _SMALLTALK_OR_UNSUPPORTED_MESSAGE
        return await _classify_and_dispatch(state, message, profile, ctx)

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
            state,
            ctx,
            result,
            source=intent.value if intent else "specialist",
            intent=intent,
        )

    # Terminal: release the lock, record the event, emit a milestone card, and
    # return the patient reply.
    state.active_intent = None
    state.specialist_history = []
    state.events.append(result)

    if isinstance(result, AppointmentBooked):
        await ctx.emit(
            MilestoneCard(
                kind="appointment",
                props={
                    "patient_id": state.patient_id,
                    "doctor_name": result.doctor_name,
                    "specialty": result.specialty,
                    "date": result.date or result.appointment_time,
                    "time": result.time,
                    "provider_id": result.provider_id,
                    "view_url": _ehr_url(result.view_url),
                },
            )
        )
    elif isinstance(result, RefillApproved):
        await ctx.emit(
            MilestoneCard(
                kind="refill",
                props={
                    "patient_id": state.patient_id,
                    "medication": result.medication,
                    "refills_remaining": result.refills_remaining,
                    "refill_request_id": result.refill_request_id,
                    "view_url": _ehr_url(result.view_url),
                    "status": "APPROVED",
                },
            )
        )
    elif isinstance(result, RefillPendingReview):
        await ctx.emit(
            MilestoneCard(
                kind="refill",
                props={
                    "patient_id": state.patient_id,
                    "medication": result.medication,
                    "refill_request_id": result.refill_request_id,
                    "view_url": _ehr_url(result.view_url),
                    "status": "PENDING",
                    "reason": result.reason,
                    "is_controlled_substance": result.is_controlled_substance,
                },
            )
        )
    elif isinstance(result, BillingInfo):
        await ctx.emit(
            MilestoneCard(
                kind="cost",
                props={
                    "patient_id": state.patient_id,
                    "estimated_cost": result.estimated_cost,
                    "currency": result.currency,
                    "specialty": result.specialty,
                    "coverage_details": result.coverage_details,
                },
            )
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
        ),
    ):
        return result.patient_reply

    return "Done."


# -------------------------------------------------------------------------
# Human escalation: demographics capture, deterministic filing & cards
# -------------------------------------------------------------------------
# identify_patient args -> report_human_escalation reported_* fields.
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
    map them to report_human_escalation's reported_* fields (best effort)."""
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


def _capture_demographics(state: FlowState) -> None:
    """Merge demographics found in the identification history into the state."""
    captured = _extract_demographics(state.id_history)
    if captured:
        state.demographics = {**state.demographics, **captured}


def _demographics_for(state: FlowState) -> Dict[str, str]:
    """Best snapshot of the patient's demographics for an escalation: the live
    identification history, overlaid with anything already persisted."""
    merged = dict(_extract_demographics(state.id_history))
    merged.update({k: v for k, v in (state.demographics or {}).items() if v})
    return merged


async def _file_escalation(
    state: FlowState,
    ctx: TurnContext,
    *,
    reason: str,
    context_summary: str,
    intent: Optional[TriageIntent],
    source: str,
) -> tuple[str, str]:
    """Deterministically create a human escalation via the EHR MCP. Returns
    ``(view_url, escalation_id)``. Raises if the MCP call fails."""
    demo = _demographics_for(state)
    args = {
        "reported_name": demo.get("reported_name", ""),
        "reported_phone": demo.get("reported_phone", ""),
        "reported_identification_number": demo.get("reported_identification_number", ""),
        "initial_intent": (intent.value if intent else source) or "unknown",
        "failure_reason": reason or "The assistant could not complete the request.",
        "patient_id": state.patient_id or "",
        "agent_notes": context_summary or "",
    }
    log.info("filing human escalation deterministically (source=%s)", source)
    result = await call_ehr_tool("report_human_escalation", args, state.patient_id)
    if isinstance(result, dict):
        # The EHR MCP returns the link as `detail_page_url` (older builds used
        # `view_url`); accept either so the in-card link always resolves.
        url = result.get("detail_page_url") or result.get("view_url") or ""
        return str(url), str(result.get("escalation_id") or "")
    return "", ""


async def _emit_escalation_card(
    state: FlowState,
    ctx: TurnContext,
    *,
    view_url: str,
    escalation_id: str,
    reason: str = "",
    intent: Optional[TriageIntent] = None,
    status: str = "NEW",
    pending: bool = False,
) -> None:
    await ctx.emit(
        MilestoneCard(
            kind="escalation",
            props={
                "patient_id": state.patient_id,
                "view_url": _ehr_url(view_url),
                "escalation_id": escalation_id,
                "reason": reason,
                "initial_intent": intent.value if intent else "",
                "status": status,
                "pending": pending,
            },
        )
    )


async def _handle_escalation(
    state: FlowState,
    ctx: TurnContext,
    result: NeedsHumanEscalation,
    source: str,
    intent: Optional[TriageIntent] = None,
) -> str:
    """Centralized NeedsHumanEscalation handling: record the event, surface the
    Escalation step, ensure the case is filed in the EHR (agent-driven, with a
    deterministic fallback for the tool-less triage), and show the card."""
    state.events.append(result)
    await ctx.emit(
        Escalation(
            source=source,
            reason=result.reason,
            context_summary=result.context_summary,
            patient_id=state.patient_id,
        )
    )
    view_url = getattr(result, "view_url", "") or ""
    escalation_id = getattr(result, "escalation_id", "") or ""
    if not view_url:
        # The agent didn't (or couldn't) file it -> do it ourselves (best effort;
        # still show the card even if the case could not be created).
        try:
            view_url, escalation_id = await _file_escalation(
                state,
                ctx,
                reason=result.reason,
                context_summary=result.context_summary,
                intent=intent,
                source=source,
            )
        except Exception as exc:  # noqa: BLE001 - best effort fallback
            log.warning("deterministic report_human_escalation failed: %s", exc)
    await _emit_escalation_card(
        state,
        ctx,
        view_url=view_url,
        escalation_id=escalation_id,
        reason=result.reason,
        intent=intent,
    )
    return result.patient_reply


async def _handle_runtime_error(state: FlowState, ctx: TurnContext, exc: Exception) -> str:
    """Handle a runtime failure after the in-agent retries are exhausted.

    Transient provider blips (overloaded/timeout/rate-limit) are NOT a reason to
    file a human case: ask the patient to retry and keep any sticky lock so the
    flow resumes. Genuine failures escalate to a human (deterministic filing +
    card); if even that filing fails, re-raise so the runner surfaces RunFailed.
    """
    if is_retryable(exc):
        log.warning("run_turn hit a transient error; asking patient to retry: %s", exc)
        return _RUNTIME_TRANSIENT_MESSAGE

    log.exception("run_turn failed, escalating to human: %s", exc)
    view_url, escalation_id = await _file_escalation(
        state,
        ctx,
        reason=f"Unexpected technical error: {exc}",
        context_summary="The assistant crashed mid-turn before completing the request.",
        intent=state.active_intent,
        source="system",
    )
    esc = NeedsHumanEscalation(
        reason=f"Unexpected technical error: {exc}",
        context_summary="Runtime failure during the turn.",
        patient_reply=_RUNTIME_ESCALATION_MESSAGE,
        escalation_id=escalation_id,
        view_url=view_url,
    )
    state.events.append(esc)
    await ctx.emit(
        Escalation(
            source="system",
            reason=esc.reason,
            context_summary=esc.context_summary,
            patient_id=state.patient_id,
        )
    )
    await _emit_escalation_card(
        state,
        ctx,
        view_url=view_url,
        escalation_id=escalation_id,
        reason=esc.reason,
        intent=state.active_intent,
    )
    return _RUNTIME_ESCALATION_MESSAGE


async def _check_pending(state: FlowState, ctx: TurnContext) -> Optional[str]:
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
        log.warning("check_pending_escalation failed: %s", exc)
        return None

    if not isinstance(result, dict) or not result.get("has_pending"):
        return None

    cases = result.get("cases") or []
    case = cases[0] if cases else {}
    log.info(
        "PENDING escalation gate: %s open case(s) for %s",
        result.get("pending_count", len(cases)),
        state.patient_id,
    )
    await ctx.emit(
        Escalation(
            source="pending-gate",
            reason="Patient has an open escalation case; blocking new requests.",
            context_summary=case.get("initial_intent", ""),
            patient_id=state.patient_id,
        )
    )
    # End the flow: drop any sticky lock so the patient isn't trapped mid-specialist.
    state.active_intent = None
    state.specialist_history = []
    await _emit_escalation_card(
        state,
        ctx,
        view_url=case.get("detail_page_url") or case.get("view_url", ""),
        escalation_id=case.get("escalation_id", ""),
        reason=case.get("initial_intent", ""),
        status="PENDING",
        pending=True,
    )
    return _PENDING_BLOCK_MESSAGE
