"""Routing Contracts Registry (the Pydantic Mandate).

**Why structured outputs?** LLM text is non-deterministic and hard to parse.
Forcing each agent to return a typed DTO lets the orchestrator use plain
`isinstance` branching — no regex, no JSON extraction, no "hope the model
followed the format".

Every patient-facing string lives in `patient_reply` (or `clarification_question`)
so language choice stays with the agent, not hardcoded templates.

This module is the shared VOCABULARY of the system: if you are reading the
repo for the first time, start here (see docs/walkthrough.md, section 9).
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field

STRUCTURED_OUTPUT_KIND_HINT = (
    "Structured output envelope: set result.kind to the EXACT PascalCase token "
    "with NO spaces (e.g. NeedMoreInfo, NOT \"Need More Info\")."
)


def output_kind_hint(output_type: Any) -> str:
    """Prompt line listing valid union member names for Pydantic AI output."""
    origin = get_origin(output_type)
    members = get_args(output_type) if origin is Union else (output_type,)
    names = ", ".join(m.__name__ for m in members if hasattr(m, "__name__"))
    return f"{STRUCTURED_OUTPUT_KIND_HINT} Valid kinds: {names}."


class TriageIntent(str, Enum):
    SCHEDULING = "SCHEDULING"
    REFILL = "REFILL"
    BILLING_QUESTION = "BILLING_QUESTION"
    SAME_DAY_SICK = "SAME_DAY_SICK"
    # A genuine actionable request that fits NO specialist above (e.g. cancel an
    # appointment, update contact data, a complaint). Routed to the collaboration
    # specialist, which looks for an offline workflow that covers it.
    OTHER_TASK = "OTHER_TASK"
    # Small talk / acknowledgements only ("gracias", "ok"): no specialist runs.
    OTHER = "OTHER"


# -------------------------------------------------------------------------
# CollaborationWorkflow vocabulary: the offline-workflow MCP that covers what
# EHREngine cannot resolve in-session. Workflow templates are discovered live
# via list_workflows; these two names are the ones our flows depend on.
# -------------------------------------------------------------------------
ESCALATION_WORKFLOW = "human-escalation-triage"
REFILL_WORKFLOW = "medication-refill-review"

# The CollaborationWorkflow MCP toolbox (shared by every agent that can start
# or follow up on an offline workflow).
WORKFLOW_TOOLS = ["list_workflows", "start_workflow", "get_workflow_status"]


# -------------------------------------------------------------------------
# UI milestone cards
# -------------------------------------------------------------------------
class MilestoneCard(BaseModel):
    """A rich inline UI card for a key moment (patient identified, appointment
    booked, refill approved, cost estimated, escalation filed). ``kind`` selects
    the React element in ``public/elements``; ``props`` are its data."""

    kind: Literal["patient", "appointment", "refill", "cost", "escalation", "workflow"]
    props: dict[str, Any] = Field(default_factory=dict)


# -------------------------------------------------------------------------
# Shared conversational DTOs
# -------------------------------------------------------------------------
class NeedMoreInfo(BaseModel):
    """Non-terminal: the agent needs another turn with the patient."""

    model_config = ConfigDict(title="NeedMoreInfo")

    clarification_question: str = Field(
        description="Question to the patient, written in the patient's language."
    )


class OutOfScope(BaseModel):
    """Non-terminal control signal: the patient's message is clearly a DIFFERENT
    request outside this specialist's scope (a topic change). The orchestrator
    releases the Sticky-Routing lock and re-triages the same message, so the
    patient is never trapped in a stale flow. Carries no patient_reply: the
    reply comes from wherever the message is re-routed."""

    model_config = ConfigDict(title="OutOfScope")

    reason: str = Field(
        description="Short note on why the message is out of scope (for logs), "
        "e.g. 'patient asked about a refill during a scheduling flow'."
    )


class NeedsHumanEscalation(BaseModel):
    """Unified warm-handoff signal. Any agent can raise it; the orchestrator
    handles every escalation identically, regardless of origin."""

    model_config = ConfigDict(title="NeedsHumanEscalation")

    reason: str = Field(description="The reason for human escalation (for staff).")
    context_summary: str = Field(description="Summary of what happened (for staff).")
    patient_reply: str = Field(
        description="What to tell the PATIENT, in the patient's language (e.g. that "
        "they are being connected to a human / nurse)."
    )
    escalation_id: str = Field(
        default="",
        description="The instance_id (as text) returned by starting the "
        "'human-escalation-triage' workflow via start_workflow. Leave empty only "
        "if the workflow could not be started.",
    )
    view_url: str = Field(
        default="",
        description="Full URL the patient can use to view the case, when one "
        "exists. Escalations filed as CollaborationWorkflow instances have no "
        "public page: leave this empty.",
    )


class WorkflowStarted(BaseModel):
    """Terminal: the request was delegated to an OFFLINE CollaborationWorkflow
    instance (staff/bots resolve it outside this session). Any specialist can
    return it after a successful start_workflow call."""

    model_config = ConfigDict(title="WorkflowStarted")

    workflow_name: str = Field(
        description="Template name that was started (e.g. 'medication-refill-review')."
    )
    instance_id: str = Field(
        description="The instance_id from the start_workflow result (as a string)."
    )
    label: str = Field(
        default="", description="Human-friendly label given to this run, if any."
    )
    summary: str = Field(
        description="What was delegated and with which inputs (for staff/logs)."
    )
    patient_reply: str = Field(
        description="What to tell the PATIENT (in the patient's language): the "
        "request was received and will be worked on offline; reference the "
        "instance id so they can ask about it later."
    )


# -------------------------------------------------------------------------
# Identification (front desk): no login -- the agent identifies the patient.
# -------------------------------------------------------------------------
class PatientIdentified(BaseModel):
    model_config = ConfigDict(title="PatientIdentified")

    patient_id: str = Field(
        description="The VERIFIED patient_code returned by the identify_patient tool "
        "(e.g. 'PAT-001'). NEVER a code the patient merely claimed."
    )
    patient_name: str = Field(
        default="", description="The patient's full name from the identify_patient result."
    )
    patient_reply: str = Field(
        description="A warm confirmation + how-can-I-help message, in the patient's "
        "language."
    )


IdentificationOutput = Union[PatientIdentified, NeedMoreInfo, NeedsHumanEscalation]


# -------------------------------------------------------------------------
# Scheduling Flow Models
# -------------------------------------------------------------------------
class AppointmentBooked(BaseModel):
    model_config = ConfigDict(title="AppointmentBooked")

    appointment_time: str = Field(description="The scheduled time.")
    provider_id: str = Field(description="The provider's ID.")
    date: str = Field(default="", description="Appointment date (YYYY-MM-DD) from the tool result.")
    time: str = Field(default="", description="Appointment start time (HH:MM) from the tool result.")
    doctor_name: str = Field(default="", description="Doctor's full name from the tool result.")
    specialty: str = Field(default="", description="Specialty/department name from the tool result.")
    view_url: str = Field(
        default="",
        description="Full URL to view the appointment. Copy it from the "
        "schedule_appointment result's `detail_page_url` field.",
    )
    patient_reply: str = Field(
        description="Confirmation message for the patient, in the patient's language."
    )


class SlotsOffered(BaseModel):
    model_config = ConfigDict(title="SlotsOffered")

    available_slots: list[str] = Field(description="List of available slots.")
    provider_id: str = Field(description="The provider's ID.")
    patient_reply: str = Field(
        description="Message presenting the slots, in the patient's language."
    )


class SchedulingFailed(BaseModel):
    model_config = ConfigDict(title="SchedulingFailed")

    reason: str = Field(description="Why scheduling failed (for staff).")
    patient_reply: str = Field(
        description="Message for the patient, in the patient's language."
    )


SchedulingOutput = Union[
    AppointmentBooked,
    SlotsOffered,
    NeedMoreInfo,
    SchedulingFailed,
    WorkflowStarted,
    OutOfScope,
    NeedsHumanEscalation,
]

# -------------------------------------------------------------------------
# Refill Flow Models
# -------------------------------------------------------------------------
class RefillApproved(BaseModel):
    model_config = ConfigDict(title="RefillApproved")

    medication: str = Field(description="The medication approved for refill.")
    refills_remaining: Optional[int] = Field(
        default=None, description="Number of refills remaining, if known."
    )
    refill_request_id: str = Field(
        description="The refill reference code (public_id from the tool result)."
    )
    view_url: str = Field(
        default="",
        description="Full URL to view the refill request. Copy it from the "
        "check_refill_status result's `detail_page_url` field.",
    )
    patient_reply: str = Field(
        description="Confirmation message for the patient, in the patient's language."
    )


class RefillPendingReview(BaseModel):
    model_config = ConfigDict(title="RefillPendingReview")

    medication: str = Field(description="The medication awaiting provider authorization.")
    refill_request_id: str = Field(
        description="The refill reference code (public_id from the tool result)."
    )
    view_url: str = Field(
        default="",
        description="Full URL to view the refill request. Copy it from the "
        "check_refill_status result's `detail_page_url` field.",
    )
    reason: str = Field(description="Why provider review or authorization is pending.")
    is_controlled_substance: bool = Field(
        default=False,
        description="True when the medication is a controlled substance.",
    )
    patient_reply: str = Field(
        description="Message for the patient, in the patient's language."
    )


class RefillDenied(BaseModel):
    model_config = ConfigDict(title="RefillDenied")

    medication: str = Field(description="The medication that was denied.")
    reason: str = Field(description="Reason for denial (for staff).")
    patient_reply: str = Field(
        description="Message for the patient, in the patient's language."
    )


RefillOutput = Union[
    RefillApproved,
    RefillPendingReview,
    RefillDenied,
    WorkflowStarted,
    NeedMoreInfo,
    OutOfScope,
    NeedsHumanEscalation,
]

# -------------------------------------------------------------------------
# Billing Flow Models
# -------------------------------------------------------------------------
class BillingInfo(BaseModel):
    model_config = ConfigDict(title="BillingInfo")

    coverage_details: str = Field(description="Coverage and/or estimated cost details.")
    estimated_cost: Optional[float] = Field(
        default=None, description="Fixed out-of-pocket cost from estimate_visit_cost, if any."
    )
    currency: str = Field(default="USD", description="Currency of estimated_cost.")
    specialty: str = Field(default="", description="Specialty the cost was estimated for.")
    patient_reply: str = Field(
        description="Message for the patient with the coverage/cost, in the patient's "
        "language."
    )


BillingOutput = Union[
    BillingInfo, WorkflowStarted, NeedMoreInfo, OutOfScope, NeedsHumanEscalation
]

# -------------------------------------------------------------------------
# Clinical Triage Flow Models (SAME_DAY_SICK)
#
# Output-Type REUSE: this agent never invents its own DTOs. It composes its
# output Union purely from DTOs that already exist, so the Orchestrator's A2A
# Universal Handler covers every branch WITHOUT new wiring.
# -------------------------------------------------------------------------
ClinicalTriageOutput = Union[
    NeedsHumanEscalation,
    AppointmentBooked,
    SlotsOffered,
    WorkflowStarted,
    NeedMoreInfo,
    OutOfScope,
]

# -------------------------------------------------------------------------
# Collaboration Flow Models (OTHER_TASK)
#
# The catch-all specialist for requests no EHR-backed specialist covers: it
# looks for an offline CollaborationWorkflow template and starts an instance.
# Output-Type Reuse: composed purely from existing DTOs.
# -------------------------------------------------------------------------
CollaborationOutput = Union[
    WorkflowStarted, NeedMoreInfo, OutOfScope, NeedsHumanEscalation
]


# -------------------------------------------------------------------------
# Intent -> MCP tools (least privilege): the exact toolbox each specialist may
# use, injected into its prompt. EHREngine tools resolve things ONLINE (in
# session); every specialist also carries the CollaborationWorkflow toolbox to
# delegate OFFLINE whatever EHREngine can't do (escalations, refill reviews).
# OTHER has no specialist (the orchestrator answers small talk itself), so it
# has no entry here.
# -------------------------------------------------------------------------
MCP_TOOLS: dict[TriageIntent, list[str]] = {
    TriageIntent.SCHEDULING: [
        "verify_insurance_eligibility",
        "check_provider_availability",
        "schedule_appointment",
        "list_insurance_payers",
        "list_medical_specialties",
        *WORKFLOW_TOOLS,
    ],
    TriageIntent.REFILL: [
        "list_patient_prescriptions",
        "check_refill_status",
        *WORKFLOW_TOOLS,
    ],
    TriageIntent.BILLING_QUESTION: [
        "verify_insurance_eligibility",
        "estimate_visit_cost",
        *WORKFLOW_TOOLS,
    ],
    TriageIntent.SAME_DAY_SICK: [
        "verify_insurance_eligibility",
        "list_medical_specialties",
        "check_provider_availability",
        "schedule_appointment",
        *WORKFLOW_TOOLS,
    ],
    TriageIntent.OTHER_TASK: [*WORKFLOW_TOOLS],
}
