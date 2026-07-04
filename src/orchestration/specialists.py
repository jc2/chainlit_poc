"""Specialist Agents for Triage Routing.

Each specialist = one Pydantic AI Agent + scoped MCP toolset + structured output
Union. **Least privilege**: prompt lists only the tools from CONTRACT_REGISTRY;
the model can't call tools it wasn't given (and shouldn't need).

Every `process_*` follows the canonical shape: build a per-turn EHR toolset
(scoped to the patient via the X-Patient-Id header), build a fresh agent bound to
it, open the MCP session with `async with server`, run it streaming, and return
the typed output plus the updated history.

No RPM specialist (we have no Remote Patient Monitoring MCP). No local idempotency
tool either: the EHR server already deduplicates (a taken slot is rejected by
`schedule_appointment`, and `request_medication_refill` has a native 24h window).
"""

from __future__ import annotations

from datetime import date
from typing import Any, List

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import ToolReturnPart

from src.orchestration.contracts import (
    CONTRACT_REGISTRY,
    AppointmentBooked,
    BillingInfo,
    BillingOutput,
    ClinicalTriageOutput,
    NeedsHumanEscalation,
    RefillOutput,
    SchedulingOutput,
    TriageIntent,
    output_kind_hint,
)
from src.logging_setup import get_logger
from src.orchestration.mcp import build_ehr_toolset
from src.orchestration.models import PatientProfile
from src.orchestration.streaming import (
    TurnContext,
    build_datetime_block,
    build_transcript_block,
    run_agent_streaming,
)

log = get_logger(__name__)


def _tools_line(intent: TriageIntent) -> str:
    """The exact EHR MCP tools this agent is expected to use (from the contract),
    injected into the prompt so the agent knows its available toolbox."""
    tools = CONTRACT_REGISTRY[intent].mcp_tools
    return (
        "Your available EHR MCP tools (call them; do not invent data): "
        + ", ".join(tools)
        + "."
    )


def _with_transcript(prompt: str, profile: PatientProfile) -> str:
    """Append the shared 'now' and the rolling conversation transcript (memory)
    to a system prompt."""
    return (
        prompt
        + build_datetime_block(profile.current_datetime)
        + build_transcript_block(profile.recent_transcript)
    )


# Shared escalation policy injected into every specialist. Escalation is a LAST
# RESORT: agents must first try to resolve obstacles WITH the patient instead of
# handing off to a human at the first hurdle. When escalation IS warranted, the
# case must be filed through the EHR (report_human_escalation) so a human gets a
# real, trackable case + link.
_ESCALATION_INSTRUCTION = (
    "ESCALATION POLICY (LAST RESORT -- do NOT escalate eagerly):\n"
    "Escalating to a human is a LAST RESORT. Do NOT call report_human_escalation "
    "or return NeedsHumanEscalation just because you hit an obstacle (e.g. "
    "insurance not active, a missing referral, no matching slot, a policy "
    "requirement). Instead, STAY in the conversation: briefly explain the "
    "situation and ask the patient how they'd like to proceed (return "
    "NeedMoreInfo), offering concrete alternatives whenever possible.\n"
    "Escalate to a human ONLY when ONE of these is true:\n"
    "  (a) the patient EXPLICITLY asks to talk to / be contacted by a human or "
    "staff member; or\n"
    "  (b) it is a genuine dead-end that persists AFTER you already tried to "
    "resolve it with the patient (the same step failed repeatedly / redundantly), "
    "or a real emergency / clinical red flag.\n"
    "When (and ONLY when) escalation is truly warranted: FIRST call "
    "report_human_escalation(reported_name, reported_phone, "
    "reported_identification_number, initial_intent, failure_reason, patient_id, "
    "agent_notes) using the patient's demographics from the conversation (pass the "
    "patient_id you are acting for). THEN return NeedsHumanEscalation, filling "
    "escalation_id and view_url (copy view_url from the result's `detail_page_url`) "
    "from that tool's result. Never return "
    "NeedsHumanEscalation without calling report_human_escalation first."
)


def _report_human_escalation_succeeded(messages: list) -> bool:
    """True iff report_human_escalation returned success in this run. Guards
    against returning NeedsHumanEscalation with a fabricated/empty case link."""
    for m in messages:
        for part in getattr(m, "parts", []):
            if (
                isinstance(part, ToolReturnPart)
                and part.tool_name == "report_human_escalation"
            ):
                content = part.content
                text = content if isinstance(content, str) else str(content)
                if '"success": true' in text.lower() or "'success': true" in text.lower():
                    return True
    return False


def _require_real_escalation(ctx: RunContext[PatientProfile], output):
    """Output validator: a NeedsHumanEscalation is only valid after a real
    report_human_escalation MCP call, so the patient-facing card has a live link."""
    if isinstance(output, NeedsHumanEscalation) and not _report_human_escalation_succeeded(
        ctx.messages
    ):
        raise ModelRetry(
            "Do NOT return NeedsHumanEscalation yet: you have not called "
            "report_human_escalation. Call it ONCE with the patient's demographics "
            "and patient_id, then return NeedsHumanEscalation with escalation_id and "
            "view_url filled from the tool result."
        )
    return output


def _schedule_succeeded(messages: list) -> bool:
    """True iff a schedule_appointment tool call returned success in this run.

    Prevents the agent from FABRICATING an AppointmentBooked without actually
    booking through the MCP (a real bug we hit: it claimed a confirmed appointment
    after only checking availability)."""
    for m in messages:
        for part in getattr(m, "parts", []):
            if isinstance(part, ToolReturnPart) and part.tool_name == "schedule_appointment":
                content = part.content
                text = content if isinstance(content, str) else str(content)
                if '"success": true' in text.lower() or "'success': true" in text.lower():
                    return True
    return False


def _estimate_visit_cost_succeeded(messages: list) -> bool:
    """True iff estimate_visit_cost returned a result in this run."""
    for m in messages:
        for part in getattr(m, "parts", []):
            if isinstance(part, ToolReturnPart) and part.tool_name == "estimate_visit_cost":
                return True
    return False


def _require_real_cost_estimate(ctx: RunContext[PatientProfile], output):
    """BillingInfo is only valid after a real estimate_visit_cost MCP call."""
    if isinstance(output, BillingInfo) and not _estimate_visit_cost_succeeded(ctx.messages):
        raise ModelRetry(
            "Do NOT return BillingInfo yet: you have not called estimate_visit_cost. "
            "Call it ONCE with the medical specialty (from the conversation). "
            "Insurance is resolved server-side — do not ask the patient for payer. "
            "Only return BillingInfo after you have the tool result."
        )
    return output


def _require_real_booking(ctx: RunContext[PatientProfile], output):
    """Output validator: an AppointmentBooked is only valid if schedule_appointment
    actually ran and succeeded; otherwise force the model to really call it."""
    if isinstance(output, AppointmentBooked) and not _schedule_succeeded(ctx.messages):
        raise ModelRetry(
            "Do NOT return AppointmentBooked yet: you have not successfully called "
            "the schedule_appointment tool. First confirm the requested doctor + "
            "time is in check_provider_availability's available_slots; if it is, call "
            "schedule_appointment(patient_id, doctor_id, date, time) and only return "
            "AppointmentBooked after it returns success=true. If the requested slot is "
            "not available, return SlotsOffered with the real open slots instead."
        )
    return output


# -------------------------------------------------------------------------
# Scheduling Agent
# -------------------------------------------------------------------------
def create_scheduling_agent(model: Any, server: MCPToolset) -> Agent[PatientProfile, SchedulingOutput]:
    agent: Agent[PatientProfile, SchedulingOutput] = Agent(
        model,
        deps_type=PatientProfile,
        output_type=SchedulingOutput,  # type: ignore[arg-type]
        toolsets=[server],
    )

    @agent.system_prompt
    def build_scheduling_prompt(ctx) -> str:
        pid = ctx.deps.patient_identifier
        today = date.today().isoformat()
        return _with_transcript(
            f"{output_kind_hint(SchedulingOutput)}\n"
            "You are a Scheduling Specialist for a healthcare clinic. "
            "ALWAYS write patient-facing text (patient_reply / clarification_question) "
            "in the SAME language the patient is using. "
            f"You are acting for patient id '{pid}'. Always pass this exact patient_id "
            "to any tool that needs one. Today's date is "
            f"{today}; use it for relative dates like 'tomorrow' or 'next week'.\n"
            f"{_tools_line(TriageIntent.SCHEDULING)}\n"
            "BE DECISIVE: if you already have the specialty, the date and the "
            "patient's insurance/payer, do NOT ask for confirmation -- proceed to "
            "verify, check availability and BOOK. If the patient said 'first "
            "available' or 'in the morning', just pick the earliest matching open "
            "slot and book it. Only return NeedMoreInfo when the specialty, date, or "
            "insurance is genuinely missing.\n"
            "ALREADY-BOOKED GUARD: if the RECENT CONVERSATION shows an appointment "
            "was ALREADY booked/confirmed for this same request (e.g. you just "
            "confirmed it), do NOT book again. A short message like 'gracias', "
            "'ok' or 'perfecto' is an acknowledgement, NOT a new booking request: "
            "reply warmly and ask if they need anything else (NeedMoreInfo). NEVER "
            "create a duplicate appointment.\n"
            "HANDLING OBSTACLES (resolve WITH the patient -- do NOT escalate at the "
            "first hurdle):\n"
            "- If verify_insurance_eligibility returns eligible=false: do NOT "
            "escalate. Return NeedMoreInfo telling the patient their coverage isn't "
            "active in our system and asking if they have a different insurer (or "
            "how they'd like to proceed).\n"
            "- If the plan is HMO and the requested specialty needs a referral the "
            "patient doesn't have: do NOT escalate. Explain that their HMO requires "
            "a primary-care referral for that specialist and ask if they'd like to "
            "book a General Practice visit instead, or if they already have a "
            "referral (NeedMoreInfo).\n"
            "- If no slot matches: return SlotsOffered or NeedMoreInfo, not an "
            "escalation.\n"
            "Goal: book an appointment for the patient. Steps:\n"
            "1. verify_insurance_eligibility (HMO needs a referral for specialists; "
            "PPO can see specialists directly). Use list_insurance_payers if you need "
            "the payer code.\n"
            "2. check_provider_availability for the requested specialty and date "
            "(use list_medical_specialties to resolve the specialty code).\n"
            "3. Find the requested slot in the returned available_slots. If the "
            "patient named a specific doctor and/or time, that EXACT slot (doctor_id "
            "+ start_time) must be present in available_slots. If it is NOT there, do "
            "NOT book: return SlotsOffered with the real open slots (or NeedMoreInfo). "
            "Never assume a slot exists.\n"
            "4. Call schedule_appointment(patient_id, doctor_id, date, time, notes) "
            "for that concrete slot and WAIT for its result. `notes` is REQUIRED: a "
            "short summary of the reason for the visit (symptoms/purpose taken from "
            "the conversation).\n"
            "CRITICAL: Only return AppointmentBooked AFTER schedule_appointment "
            "returns success=true. When you do, fill date, time, doctor_name, "
            "specialty and view_url from the schedule_appointment result (copy "
            "view_url from its `detail_page_url`). NEVER claim a "
            "booking you "
            "did not actually make through the tool. If you only presented options, "
            "return SlotsOffered; if "
            "you need info, NeedMoreInfo; if booking failed, SchedulingFailed. Only use "
            "scheduling/insurance tools; never call refill tools.\n"
            f"{_ESCALATION_INSTRUCTION}",
            ctx.deps,
        )

    agent.output_validator(_require_real_booking)
    agent.output_validator(_require_real_escalation)
    return agent


async def process_scheduling_message(
    patient_id: str,
    message: str,
    message_history: List[Any],
    ctx: TurnContext,
    profile: PatientProfile,
) -> tuple[SchedulingOutput, List[Any]]:
    server = build_ehr_toolset(patient_id)
    agent = create_scheduling_agent(ctx.model, server)
    log.info("SCHEDULING: opening EHR MCP session (patient=%s)...", patient_id)
    async with server:
        return await run_agent_streaming(
            agent,
            message,
            deps=profile,
            message_history=message_history,
            ctx=ctx,
            agent_label="Scheduling",
        )


# -------------------------------------------------------------------------
# Refill Agent
# -------------------------------------------------------------------------
def create_refill_agent(model: Any, server: MCPToolset) -> Agent[PatientProfile, RefillOutput]:
    agent: Agent[PatientProfile, RefillOutput] = Agent(
        model,
        deps_type=PatientProfile,
        output_type=RefillOutput,  # type: ignore[arg-type]
        toolsets=[server],
    )

    @agent.system_prompt
    def build_refill_prompt(ctx) -> str:
        pid = ctx.deps.patient_identifier
        return _with_transcript(
            f"{output_kind_hint(RefillOutput)}\n"
            "You are a Medication Refill Specialist. "
            "ALWAYS write patient-facing text (patient_reply / clarification_question) "
            "in the SAME language the patient is using. "
            f"You are acting for patient id '{pid}'. Always pass this exact patient_id "
            "to any tool that needs one.\n"
            f"{_tools_line(TriageIntent.REFILL)}\n"
            "REFILL WORKFLOW — two paths:\n"
            "PATH A — New refill request:\n"
            "1. list_patient_prescriptions to find the patient's prescriptions.\n"
            "2. If the patient did not specify which medication and there are several "
            "active ones, return NeedMoreInfo to ask which one.\n"
            "3. Call request_medication_refill(patient_id, prescription_id). It is "
            "idempotent server-side; do not retry on success.\n"
            "4. Map the tool status EXACTLY:\n"
            "   - APPROVED -> RefillApproved (medication, refills_remaining, "
            "refill_request_id=public_id, view_url=detail_page_url).\n"
            "   - NEEDS_PROVIDER_REVIEW -> RefillPendingReview (NOT "
            "NeedsHumanEscalation). Fill medication, refill_request_id=public_id, "
            "view_url=detail_page_url, reason, and is_controlled_substance from the "
            "prescription. "
            "Explain in patient_reply that the request was submitted and awaits "
            "provider authorization. If is_controlled_substance is true, SUGGEST "
            "the patient can ask to be connected with staff — do NOT escalate "
            "unless they explicitly request a human.\n"
            "   - DENIED -> RefillDenied.\n"
            "PATH B — Status check (patient asks if a refill was approved or gives "
            "a reference code):\n"
            "1. Call check_refill_status(patient_id, refill_id) with the public_id "
            "(refill reference code). If unknown, check RECENT CONVERSATION or ask "
            "via NeedMoreInfo.\n"
            "2. Map the result EXACTLY:\n"
            "   - is_authorized=true / authorization_status=AUTHORIZED -> "
            "RefillApproved.\n"
            "   - authorization_status=PENDING -> RefillPendingReview. If the "
            "medication is controlled and still not authorized, patient_reply should "
            "suggest human escalation as an option (do not auto-escalate).\n"
            "   - status=DENIED -> RefillDenied.\n"
            "Only use refill tools; never invent refill data.\n"
            f"{_ESCALATION_INSTRUCTION}",
            ctx.deps,
        )

    agent.output_validator(_require_real_escalation)
    return agent


async def process_refill_message(
    patient_id: str,
    message: str,
    message_history: List[Any],
    ctx: TurnContext,
    profile: PatientProfile,
) -> tuple[RefillOutput, List[Any]]:
    server = build_ehr_toolset(patient_id)
    agent = create_refill_agent(ctx.model, server)
    log.info("REFILL: opening EHR MCP session (patient=%s)...", patient_id)
    async with server:
        return await run_agent_streaming(
            agent,
            message,
            deps=profile,
            message_history=message_history,
            ctx=ctx,
            agent_label="Refill",
        )


# -------------------------------------------------------------------------
# Billing Agent (real cost path via estimate_visit_cost)
# -------------------------------------------------------------------------
def create_billing_agent(model: Any, server: MCPToolset) -> Agent[PatientProfile, BillingOutput]:
    agent: Agent[PatientProfile, BillingOutput] = Agent(
        model,
        deps_type=PatientProfile,
        output_type=BillingOutput,  # type: ignore[arg-type]
        toolsets=[server],
    )

    @agent.system_prompt
    def build_billing_prompt(ctx) -> str:
        pid = ctx.deps.patient_identifier
        return _with_transcript(
            f"{output_kind_hint(BillingOutput)}\n"
            "You are a Financial Responsibility Specialist. "
            "ALWAYS write patient-facing text (patient_reply / clarification_question) "
            "in the SAME language the patient is using. "
            f"You are acting for patient id '{pid}'. Always pass this exact patient_id "
            "to any tool that needs one.\n"
            f"{_tools_line(TriageIntent.BILLING_QUESTION)}\n"
            "For a COST estimate, IMMEDIATELY call estimate_visit_cost ONCE with the "
            "specialty from RECENT CONVERSATION (e.g. NEUROLOGY if they booked a "
            "neurologist). It derives the patient's insurance server-side automatically, "
            "so you must NEVER ask the patient for their insurance/payer and NEVER "
            "verify insurance just to give a cost. Use list_medical_specialties only "
            "if you don't know the specialty code. Only call verify_insurance_eligibility "
            "if the patient EXPLICITLY asks about coverage/eligibility (not cost), and "
            "at most once.\n"
            "Then return BillingInfo with a clear, concise summary in coverage_details, "
            "and fill estimated_cost, currency and specialty from the estimate_visit_cost "
            "result. If the specialty is genuinely unknown (not in the conversation), return "
            "NeedMoreInfo. If the patient needs something beyond a fixed-cost estimate "
            "(claims, disputes, payment plans), return NeedsHumanEscalation. Only use "
            "insurance/billing tools.\n"
            f"{_ESCALATION_INSTRUCTION}",
            ctx.deps,
        )

    agent.output_validator(_require_real_cost_estimate)
    agent.output_validator(_require_real_escalation)
    return agent


async def process_billing_message(
    patient_id: str,
    message: str,
    message_history: List[Any],
    ctx: TurnContext,
    profile: PatientProfile,
) -> tuple[BillingOutput, List[Any]]:
    server = build_ehr_toolset(patient_id)
    agent = create_billing_agent(ctx.model, server)
    log.info("BILLING: opening EHR MCP session (patient=%s)...", patient_id)
    async with server:
        return await run_agent_streaming(
            agent,
            message,
            deps=profile,
            message_history=message_history,
            ctx=ctx,
            agent_label="Billing",
        )


# -------------------------------------------------------------------------
# Clinical Triage Agent (SAME_DAY_SICK): 2nd clinical screen + same-day booking
#
# Defense-in-depth: a deeper red-flag re-screen for cases that survived the
# inbound triage. Safety over convenience -- when in doubt, escalate. It can also
# book a genuine same-day appointment. Its output Union reuses existing DTOs, so
# the orchestrator's A2A handler needs no new branch.
# -------------------------------------------------------------------------
def create_clinical_triage_agent(model: Any, server: MCPToolset) -> Agent[PatientProfile, ClinicalTriageOutput]:
    agent: Agent[PatientProfile, ClinicalTriageOutput] = Agent(
        model,
        deps_type=PatientProfile,
        output_type=ClinicalTriageOutput,  # type: ignore[arg-type]
        toolsets=[server],
    )

    @agent.system_prompt
    def build_clinical_triage_prompt(ctx) -> str:
        pid = ctx.deps.patient_identifier
        today = date.today().isoformat()
        return _with_transcript(
            f"{output_kind_hint(ClinicalTriageOutput)}\n"
            "You are a SAME-DAY-SICK clinical TRIAGE agent. You are NOT a diagnosis or "
            "treatment agent. NEVER diagnose, NEVER recommend medications, NEVER give "
            "medical advice.\n"
            "ALWAYS write patient-facing text (patient_reply / clarification_question) "
            "in the SAME language the patient is using.\n"
            f"You are acting for patient id '{pid}'. Always pass this exact patient_id "
            f"to any tool that needs one. TODAY is {today}; use it to book same-day.\n"
            "Least-privilege: you may ONLY use verify_insurance_eligibility, "
            "list_medical_specialties, check_provider_availability, schedule_appointment. "
            "NEVER call refill tools.\n"
            "STEP 1 - Red-flag screen (ABSOLUTE PRIORITY): ONLY a true emergency red "
            "flag escalates here -- chest pain, difficulty breathing, severe "
            "bleeding, stroke/FAST signs, severe abdominal pain, high fever with "
            "neck stiffness, suicidal ideation, sudden 'worst headache of my life' / "
            "thunderclap headache, etc. For those, return NeedsHumanEscalation "
            "IMMEDIATELY and do NOT schedule anything.\n"
            "IMPORTANT: persistent but non-emergency symptoms are NOT red flags by "
            "themselves (e.g. a headache lasting several days, a lingering cough, "
            "mild ongoing pain). Do NOT escalate those -- book a same-day General "
            "Practice visit (STEP 2) so a provider can assess them in person. Escalate "
            "ONLY for genuine emergency red flags or if the patient EXPLICITLY asks "
            "to speak with a human.\n"
            "STEP 2 - Same-day booking (when NO emergency red flags): if the patient "
            "wants to be seen today for a benign or persistent-but-non-emergency "
            "issue, book a same-day 'General Practice' appointment: "
            f"(1) verify_insurance_eligibility; (2) check_provider_availability for "
            f"'General Practice' on {today} and pick a real open slot; (3) call "
            "schedule_appointment(patient_id, doctor_id, date, time, notes) and WAIT "
            "for its result (`notes` REQUIRED: the reason for the same-day visit). "
            "Only return AppointmentBooked AFTER schedule_appointment returns "
            "success=true (fill date, time, doctor_name, specialty, view_url from its "
            "result; copy view_url from its `detail_page_url`) -- NEVER claim a booking "
            "you did not actually make. If you only present "
            "options, return SlotsOffered.\n"
            f"{_tools_line(TriageIntent.SAME_DAY_SICK)}\n"
            "If you lack clinical info to choose STEP 1 vs STEP 2, return NeedMoreInfo "
            "with a specific question.\n"
            f"{_ESCALATION_INSTRUCTION}",
            ctx.deps,
        )

    agent.output_validator(_require_real_booking)
    agent.output_validator(_require_real_escalation)
    return agent


async def process_clinical_triage_message(
    patient_id: str,
    message: str,
    message_history: List[Any],
    ctx: TurnContext,
    profile: PatientProfile,
) -> tuple[ClinicalTriageOutput, List[Any]]:
    server = build_ehr_toolset(patient_id)
    agent = create_clinical_triage_agent(ctx.model, server)
    log.info("SAME_DAY_SICK: opening EHR MCP session (patient=%s)...", patient_id)
    async with server:
        return await run_agent_streaming(
            agent,
            message,
            deps=profile,
            message_history=message_history,
            ctx=ctx,
            agent_label="Same-day sick",
        )
