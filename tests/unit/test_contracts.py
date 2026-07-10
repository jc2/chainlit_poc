"""Unit tests for the A2A contracts: DTO serialization and the registry shape.

No network, no LLM. These pin the routing vocabulary the orchestrator branches on.
"""

from src.orchestration.contracts import (
    MCP_TOOLS,
    WORKFLOW_TOOLS,
    AppointmentBooked,
    BillingInfo,
    BillingOutput,
    ClinicalTriageOutput,
    CollaborationOutput,
    IdentificationOutput,
    NeedMoreInfo,
    NeedsHumanEscalation,
    OutOfScope,
    PatientIdentified,
    RefillApproved,
    RefillOutput,
    RefillPendingReview,
    SchedulingOutput,
    TriageIntent,
    WorkflowStarted,
)


def test_intents_exclude_rpm():
    values = {i.value for i in TriageIntent}
    assert values == {
        "SCHEDULING",
        "REFILL",
        "BILLING_QUESTION",
        "SAME_DAY_SICK",
        "OTHER_TASK",
        "OTHER",
    }
    assert "RPM_ANALYSIS" not in values


def test_mcp_tools_cover_every_specialist_intent_and_have_no_rpm():
    # Every intent except OTHER (small talk, no specialist) has a toolbox.
    assert set(MCP_TOOLS) == set(TriageIntent) - {TriageIntent.OTHER}
    # Billing now has a real cost tool (improvement over the reference).
    assert "estimate_visit_cost" in MCP_TOOLS[TriageIntent.BILLING_QUESTION]
    assert "check_refill_status" in MCP_TOOLS[TriageIntent.REFILL]
    # No toolbox references RPM tools.
    all_tools = {t for tools in MCP_TOOLS.values() for t in tools}
    assert "analyze_patient_monitoring" not in all_tools


def test_moved_tools_no_longer_wired_and_workflows_are():
    # Escalations and new refill requests moved to CollaborationWorkflow: no
    # toolbox may still reference the removed EHR tools.
    all_tools = {t for tools in MCP_TOOLS.values() for t in tools}
    assert "report_human_escalation" not in all_tools
    assert "request_medication_refill" not in all_tools
    # Every specialist carries the CollaborationWorkflow toolbox (offline
    # fallback + escalation filing).
    for intent, tools in MCP_TOOLS.items():
        for workflow_tool in WORKFLOW_TOOLS:
            assert workflow_tool in tools, (intent, workflow_tool)


def test_dto_roundtrip_serialization_carries_patient_reply():
    # Patient-facing text lives in the contract (written in the patient's language).
    booked = AppointmentBooked(
        appointment_time="2026-06-15 09:30",
        provider_id="7",
        patient_reply="Tu cita quedo agendada para el 15 de junio a las 09:30.",
    )
    assert AppointmentBooked.model_validate_json(booked.model_dump_json()) == booked
    assert booked.patient_reply.startswith("Tu cita")

    info = BillingInfo(
        coverage_details="PPO, $40 copay for Dermatology",
        patient_reply="Tu copago de dermatologia es de $40.",
    )
    assert info.coverage_details.startswith("PPO")
    assert "$40" in info.patient_reply

    started = WorkflowStarted(
        workflow_name="medication-refill-review",
        instance_id="7",
        summary="Refill of Lisinopril 10mg delegated for review.",
        patient_reply="Tu solicitud quedo en revision; tu referencia es la #7.",
    )
    assert WorkflowStarted.model_validate_json(started.model_dump_json()) == started
    assert "#7" in started.patient_reply


def test_identification_union_shape():
    assert PatientIdentified in IdentificationOutput.__args__
    assert NeedMoreInfo in IdentificationOutput.__args__
    assert NeedsHumanEscalation in IdentificationOutput.__args__
    ident = PatientIdentified(patient_id="PAT-003", patient_reply="Hola, te encontre.")
    assert ident.patient_id == "PAT-003"


def test_unions_admit_their_members():
    # Each Union must accept the DTOs the orchestrator's handler branches on.
    assert AppointmentBooked in SchedulingOutput.__args__
    assert NeedsHumanEscalation in SchedulingOutput.__args__
    assert RefillApproved.__name__ == "RefillApproved"
    assert RefillPendingReview in RefillOutput.__args__
    assert NeedMoreInfo in BillingOutput.__args__
    # Every specialist can delegate offline work (WorkflowStarted is terminal).
    for union in (
        SchedulingOutput,
        RefillOutput,
        BillingOutput,
        ClinicalTriageOutput,
        CollaborationOutput,
    ):
        assert WorkflowStarted in union.__args__
    # ClinicalTriage reuses existing DTOs (Output-Type Reuse): no new types.
    for member in ClinicalTriageOutput.__args__:
        assert member in {
            NeedsHumanEscalation,
            AppointmentBooked,
            NeedMoreInfo,
            OutOfScope,
            WorkflowStarted,
        } or member.__name__ == "SlotsOffered"
    # The collaboration specialist (OTHER_TASK) also composes only existing DTOs.
    assert set(CollaborationOutput.__args__) == {
        WorkflowStarted,
        NeedMoreInfo,
        OutOfScope,
        NeedsHumanEscalation,
    }


def test_every_specialist_union_admits_out_of_scope():
    # The Sticky-Routing exit: every specialist can signal a topic change so the
    # orchestrator releases the lock and re-triages (identification/triage don't:
    # they run before any lock exists).
    for union in (
        SchedulingOutput,
        RefillOutput,
        BillingOutput,
        ClinicalTriageOutput,
        CollaborationOutput,
    ):
        assert OutOfScope in union.__args__
    assert OutOfScope not in IdentificationOutput.__args__
