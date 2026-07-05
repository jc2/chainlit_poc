"""Unit tests for the A2A contracts: DTO serialization and the registry shape.

No network, no LLM. These pin the routing vocabulary the orchestrator branches on.
"""

from src.orchestration.contracts import (
    CONTRACT_REGISTRY,
    AppointmentBooked,
    BillingInfo,
    BillingOutput,
    ClinicalTriageOutput,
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
)


def test_intents_exclude_rpm():
    values = {i.value for i in TriageIntent}
    assert values == {
        "SCHEDULING",
        "REFILL",
        "BILLING_QUESTION",
        "SAME_DAY_SICK",
        "OTHER",
    }
    assert "RPM_ANALYSIS" not in values


def test_registry_covers_every_intent_and_has_no_rpm():
    assert set(CONTRACT_REGISTRY.keys()) == set(TriageIntent)
    # Billing now has a real cost tool (improvement over the reference).
    assert "estimate_visit_cost" in CONTRACT_REGISTRY[TriageIntent.BILLING_QUESTION].mcp_tools
    assert "check_refill_status" in CONTRACT_REGISTRY[TriageIntent.REFILL].mcp_tools
    # No registry entry references RPM tools.
    all_tools = {t for c in CONTRACT_REGISTRY.values() for t in c.mcp_tools}
    assert "analyze_patient_monitoring" not in all_tools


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
    # ClinicalTriage reuses existing DTOs (Output-Type Reuse): no new types.
    for member in ClinicalTriageOutput.__args__:
        assert member in {
            NeedsHumanEscalation,
            AppointmentBooked,
            NeedMoreInfo,
            OutOfScope,
        } or member.__name__ == "SlotsOffered"


def test_every_specialist_union_admits_out_of_scope():
    # The Sticky-Routing exit: every specialist can signal a topic change so the
    # orchestrator releases the lock and re-triages (identification/triage don't:
    # they run before any lock exists).
    for union in (SchedulingOutput, RefillOutput, BillingOutput, ClinicalTriageOutput):
        assert OutOfScope in union.__args__
    assert OutOfScope not in IdentificationOutput.__args__
