"""Specialist Agents for Triage Routing.

Each specialist = one Pydantic AI Agent + scoped MCP toolsets + structured output
Union. **Least privilege**: prompt lists only the tools from MCP_TOOLS;
the model can't call tools it wasn't given (and shouldn't need).

Two MCPs back every specialist:
- EHREngine (online): resolves things IN-SESSION (identify, verify, book, list,
  estimate, status checks). Patient-scoped via the X-Patient-Id header.
- CollaborationWorkflow (offline): whatever EHREngine cannot do is delegated as
  a workflow instance (refill reviews, human escalations, future back-office
  tasks) that staff/bots resolve later. Acts as the trusted 'agent-health-tech'
  WorkflowUser (injected deterministically).

Every `process_*` follows the canonical shape: build the per-turn toolsets,
build a fresh agent bound to them, open the MCP sessions with `async with`,
run it, and return the typed output plus the updated history.

No RPM specialist (we have no Remote Patient Monitoring MCP). No local idempotency
tool either: the EHR server rejects a taken slot in `schedule_appointment`, and
the refill-review workflow deduplicates via its own `gate_duplicate`.

Learning tip: all five specialists share ONE canonical shape (factory that
builds prompt + toolsets + validators, and a `process_*` runner). Read the
scheduling agent first, then diff the others against it — what changes is only
the role prompt, the output union and the validators. See docs/walkthrough.md.
"""

from __future__ import annotations

from datetime import date
from typing import Any, List

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.mcp import MCPToolset

from src.orchestration.agent_common import (
    ESCALATION_INSTRUCTION,
    TOPIC_CHANGE_INSTRUCTION,
    WORKFLOW_DELEGATION_INSTRUCTION,
    PatientProfile,
    TurnContext,
    available_tool_names,
    build_collab_toolset,
    build_datetime_block,
    build_ehr_toolset,
    build_transcript_block,
    require_real_escalation,
    require_real_workflow_start,
    run_agent,
    tool_returned_success,
    tool_was_called,
)
from src.orchestration.contracts import (
    MCP_TOOLS,
    REFILL_WORKFLOW,
    AppointmentBooked,
    BillingInfo,
    BillingOutput,
    ClinicalTriageOutput,
    CollaborationOutput,
    RefillOutput,
    SchedulingOutput,
    TriageIntent,
    output_kind_hint,
)


def _today_iso(profile: PatientProfile) -> str:
    """The turn's ISO date from the shared clock the context injected, so prompts
    never mix the server's date.today() with the patient-local current_datetime.
    Falls back to the server date when no clock was provided (unit tests)."""
    return profile.current_date or date.today().isoformat()


def _tools_line(intent: TriageIntent) -> str:
    """The exact MCP tools this agent is expected to use (from MCP_TOOLS),
    injected into the prompt so the agent knows its available toolbox. When the
    startup tool catalog is loaded, tools that no live MCP actually exposes are
    dropped so the agent is never told to call something that does not exist."""
    live = available_tool_names()
    tools = [t for t in MCP_TOOLS[intent] if not live or t in live]
    return (
        "Your available MCP tools (call them; do not invent data): "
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


def _require_real_cost_estimate(ctx: RunContext[PatientProfile], output):
    """BillingInfo is only valid after a real estimate_visit_cost MCP call."""
    if isinstance(output, BillingInfo) and not tool_was_called(
        ctx.messages, "estimate_visit_cost"
    ):
        raise ModelRetry(
            "Do NOT return BillingInfo yet: you have not called estimate_visit_cost. "
            "Call it ONCE with the medical specialty (from the conversation). "
            "Insurance is resolved server-side — do not ask the patient for payer. "
            "Only return BillingInfo after you have the tool result."
        )
    return output


def _require_real_booking(ctx: RunContext[PatientProfile], output):
    """Output validator: an AppointmentBooked is only valid if schedule_appointment
    actually ran and succeeded; otherwise force the model to really call it.
    Prevents the agent from FABRICATING an AppointmentBooked without booking
    through the MCP (a real bug we hit: it claimed a confirmed appointment after
    only checking availability)."""
    if isinstance(output, AppointmentBooked) and not tool_returned_success(
        ctx.messages, "schedule_appointment"
    ):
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
def create_scheduling_agent(
    model: Any, toolsets: List[MCPToolset]
) -> Agent[PatientProfile, SchedulingOutput]:
    agent: Agent[PatientProfile, SchedulingOutput] = Agent(
        model,
        deps_type=PatientProfile,
        output_type=SchedulingOutput,  # type: ignore[arg-type]
        toolsets=toolsets,
    )

    @agent.system_prompt
    def build_scheduling_prompt(ctx) -> str:
        pid = ctx.deps.patient_identifier
        today = _today_iso(ctx.deps)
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
            "Requests the EHR tools cannot do (e.g. CANCEL or RESCHEDULE an "
            "existing appointment) are candidates for an offline workflow — see "
            "OFFLINE WORKFLOWS below.\n"
            f"{WORKFLOW_DELEGATION_INSTRUCTION}\n"
            f"{TOPIC_CHANGE_INSTRUCTION}\n"
            f"{ESCALATION_INSTRUCTION}",
            ctx.deps,
        )

    agent.output_validator(_require_real_booking)
    agent.output_validator(require_real_workflow_start)
    agent.output_validator(require_real_escalation)
    return agent


async def process_scheduling_message(
    patient_id: str,
    message: str,
    message_history: List[Any],
    ctx: TurnContext,
    profile: PatientProfile,
) -> tuple[SchedulingOutput, List[Any]]:
    server = build_ehr_toolset(patient_id)
    collab = build_collab_toolset()
    agent = create_scheduling_agent(ctx.model_for("scheduling"), [server, collab])
    async with server, collab:
        return await run_agent(
            agent, message, deps=profile, message_history=message_history, ctx=ctx
        )


# -------------------------------------------------------------------------
# Refill Agent
#
# The EHR no longer takes refill requests in-session: a NEW refill is delegated
# to the offline 'medication-refill-review' workflow (pharmacist / provider /
# PDMP review happen there). Status checks stay on the EHR (check_refill_status)
# because the workflow dispenses through the EHR when it completes.
# -------------------------------------------------------------------------
def create_refill_agent(
    model: Any, toolsets: List[MCPToolset]
) -> Agent[PatientProfile, RefillOutput]:
    agent: Agent[PatientProfile, RefillOutput] = Agent(
        model,
        deps_type=PatientProfile,
        output_type=RefillOutput,  # type: ignore[arg-type]
        toolsets=toolsets,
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
            "to any EHR tool that needs one.\n"
            f"{_tools_line(TriageIntent.REFILL)}\n"
            "REFILL — two paths:\n"
            "PATH A — New refill request (delegated OFFLINE):\n"
            "1. list_patient_prescriptions to find the patient's prescriptions.\n"
            "2. If the patient did not specify which medication and there are several "
            "active ones, return NeedMoreInfo to ask which one.\n"
            f"3. Start the '{REFILL_WORKFLOW}' workflow: call list_workflows to get "
            "its current version and inputs schema, then call start_workflow with "
            "ALL THREE required fields nested inside the single 'inputs' dict. "
            "Complete example of a correct call: start_workflow(username="
            f"'agent-health-tech', name='{REFILL_WORKFLOW}', version=1, "
            f"inputs={{'patient_code': '{pid}', 'prescription_id': 'RX-123', "
            "'medication': 'Lisinopril 10mg'}}) — but use the REAL prescription_id "
            "and medication from the list_patient_prescriptions result. NEVER pass "
            "these fields as top-level parameters or dot-notation, and NEVER send "
            "an empty inputs dict. Do not retry after ok=true.\n"
            "4. After start_workflow returns ok=true, return WorkflowStarted "
            f"(workflow_name='{REFILL_WORKFLOW}', instance_id from the result). "
            "Explain in patient_reply that the refill request was submitted for "
            "review (pharmacist/provider work on it offline) and give them the "
            "instance id as their reference. Do NOT promise approval: the review "
            "decides.\n"
            "PATH B — Status check (patient asks if a refill was approved or gives "
            "a reference code):\n"
            "1. For an EHR refill reference code (public_id): call "
            "check_refill_status(patient_id, refill_id). If unknown, check RECENT "
            "CONVERSATION or ask via NeedMoreInfo. Map the result EXACTLY:\n"
            "   - is_authorized=true / authorization_status=AUTHORIZED -> "
            "RefillApproved.\n"
            "   - authorization_status=PENDING -> RefillPendingReview. If the "
            "medication is controlled and still not authorized, patient_reply should "
            "suggest human escalation as an option (do not auto-escalate).\n"
            "   - status=DENIED -> RefillDenied.\n"
            "2. For a workflow instance id (a number from a previous WorkflowStarted): "
            "call get_workflow_status(instance_id) and summarize progress in "
            "patient_reply via NeedMoreInfo (ask if they need anything else).\n"
            "Only use refill/workflow tools; never invent refill data.\n"
            f"{WORKFLOW_DELEGATION_INSTRUCTION}\n"
            f"{TOPIC_CHANGE_INSTRUCTION}\n"
            f"{ESCALATION_INSTRUCTION}",
            ctx.deps,
        )

    agent.output_validator(require_real_workflow_start)
    agent.output_validator(require_real_escalation)
    return agent


async def process_refill_message(
    patient_id: str,
    message: str,
    message_history: List[Any],
    ctx: TurnContext,
    profile: PatientProfile,
) -> tuple[RefillOutput, List[Any]]:
    server = build_ehr_toolset(patient_id)
    collab = build_collab_toolset()
    agent = create_refill_agent(ctx.model_for("refill"), [server, collab])
    async with server, collab:
        return await run_agent(
            agent, message, deps=profile, message_history=message_history, ctx=ctx
        )


# -------------------------------------------------------------------------
# Billing Agent (real cost path via estimate_visit_cost)
# -------------------------------------------------------------------------
def create_billing_agent(
    model: Any, toolsets: List[MCPToolset]
) -> Agent[PatientProfile, BillingOutput]:
    agent: Agent[PatientProfile, BillingOutput] = Agent(
        model,
        deps_type=PatientProfile,
        output_type=BillingOutput,  # type: ignore[arg-type]
        toolsets=toolsets,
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
            "(claims, disputes, payment plans), look for a matching offline workflow "
            "(see OFFLINE WORKFLOWS); if none exists, follow the ESCALATION POLICY. "
            "Only use insurance/billing/workflow tools.\n"
            f"{WORKFLOW_DELEGATION_INSTRUCTION}\n"
            f"{TOPIC_CHANGE_INSTRUCTION}\n"
            f"{ESCALATION_INSTRUCTION}",
            ctx.deps,
        )

    agent.output_validator(_require_real_cost_estimate)
    agent.output_validator(require_real_workflow_start)
    agent.output_validator(require_real_escalation)
    return agent


async def process_billing_message(
    patient_id: str,
    message: str,
    message_history: List[Any],
    ctx: TurnContext,
    profile: PatientProfile,
) -> tuple[BillingOutput, List[Any]]:
    server = build_ehr_toolset(patient_id)
    collab = build_collab_toolset()
    agent = create_billing_agent(ctx.model_for("billing"), [server, collab])
    async with server, collab:
        return await run_agent(
            agent, message, deps=profile, message_history=message_history, ctx=ctx
        )


# -------------------------------------------------------------------------
# Clinical Triage Agent (SAME_DAY_SICK): 2nd clinical screen + same-day booking
#
# Defense-in-depth: a deeper red-flag re-screen for cases that survived the
# inbound triage. Safety over convenience -- when in doubt, escalate. It can also
# book a genuine same-day appointment. Its output Union reuses existing DTOs, so
# the orchestrator's A2A handler needs no new branch.
# -------------------------------------------------------------------------
def create_clinical_triage_agent(
    model: Any, toolsets: List[MCPToolset]
) -> Agent[PatientProfile, ClinicalTriageOutput]:
    agent: Agent[PatientProfile, ClinicalTriageOutput] = Agent(
        model,
        deps_type=PatientProfile,
        output_type=ClinicalTriageOutput,  # type: ignore[arg-type]
        toolsets=toolsets,
    )

    @agent.system_prompt
    def build_clinical_triage_prompt(ctx) -> str:
        pid = ctx.deps.patient_identifier
        today = _today_iso(ctx.deps)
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
            f"{WORKFLOW_DELEGATION_INSTRUCTION}\n"
            f"{TOPIC_CHANGE_INSTRUCTION}\n"
            f"{ESCALATION_INSTRUCTION}",
            ctx.deps,
        )

    agent.output_validator(_require_real_booking)
    agent.output_validator(require_real_workflow_start)
    agent.output_validator(require_real_escalation)
    return agent


async def process_clinical_triage_message(
    patient_id: str,
    message: str,
    message_history: List[Any],
    ctx: TurnContext,
    profile: PatientProfile,
) -> tuple[ClinicalTriageOutput, List[Any]]:
    server = build_ehr_toolset(patient_id)
    collab = build_collab_toolset()
    # clinical_triage is the safety-critical role -> strongest tier (TIER_3).
    agent = create_clinical_triage_agent(ctx.model_for("clinical_triage"), [server, collab])
    async with server, collab:
        return await run_agent(
            agent, message, deps=profile, message_history=message_history, ctx=ctx
        )


# -------------------------------------------------------------------------
# Collaboration Agent (OTHER_TASK): the catch-all for genuine requests no
# EHR-backed specialist covers. It ONLY has the CollaborationWorkflow toolbox:
# it searches the available workflow templates, gathers the required inputs and
# starts an instance — or, when nothing matches, resolves expectations with the
# patient / escalates per the shared policy.
# -------------------------------------------------------------------------
def create_collaboration_agent(
    model: Any, toolsets: List[MCPToolset]
) -> Agent[PatientProfile, CollaborationOutput]:
    agent: Agent[PatientProfile, CollaborationOutput] = Agent(
        model,
        deps_type=PatientProfile,
        output_type=CollaborationOutput,  # type: ignore[arg-type]
        toolsets=toolsets,
    )

    @agent.system_prompt
    def build_collaboration_prompt(ctx) -> str:
        pid = ctx.deps.patient_identifier
        return _with_transcript(
            f"{output_kind_hint(CollaborationOutput)}\n"
            "You are the Back-Office Delegation Specialist of a healthcare clinic. "
            "ALWAYS write patient-facing text (patient_reply / clarification_question) "
            "in the SAME language the patient is using. "
            f"You are acting for patient id '{pid}'; include it in any workflow "
            "input that identifies the patient (e.g. patient_code).\n"
            f"{_tools_line(TriageIntent.OTHER_TASK)}\n"
            "The patient's request could not be handled by the online EHR "
            "specialists (scheduling, refills, billing, same-day visits). Your job "
            "is to find an OFFLINE workflow that covers it and start an instance — "
            "follow OFFLINE WORKFLOWS below. ALWAYS call list_workflows first: "
            "never assume which templates exist. Be honest when nothing matches: "
            "briefly say what you CAN help with instead, and never fabricate a "
            "capability or an instance id.\n"
            f"{WORKFLOW_DELEGATION_INSTRUCTION}\n"
            f"{TOPIC_CHANGE_INSTRUCTION}\n"
            f"{ESCALATION_INSTRUCTION}",
            ctx.deps,
        )

    agent.output_validator(require_real_workflow_start)
    agent.output_validator(require_real_escalation)
    return agent


async def process_collaboration_message(
    patient_id: str,
    message: str,
    message_history: List[Any],
    ctx: TurnContext,
    profile: PatientProfile,
) -> tuple[CollaborationOutput, List[Any]]:
    collab = build_collab_toolset()
    agent = create_collaboration_agent(ctx.model_for("collaboration"), [collab])
    async with collab:
        return await run_agent(
            agent, message, deps=profile, message_history=message_history, ctx=ctx
        )
