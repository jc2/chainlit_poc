"""Domain models for agent context (Domain-Driven Design for Agent Context).

Instead of letting the LLM guess categorical data from raw transcripts, we
enforce strict Enums and a typed `PatientProfile`. This prevents "Context Rot"
and enables deterministic control flow downstream.

Ported from jc2/health-tech. In this POC `PatientProfile` is hydrated thin (just
the identity) -- the source of truth for insurance, prescriptions and costs is
the EHR MCP, queried by the specialists at run time. The enums and the richer
fields are kept so the Event Sourcing write-path can be added later without
touching the agents (see context_assembler.build_patient_profile).
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class InsuranceType(str, Enum):
    HMO = "HMO"
    PPO = "PPO"
    NONE = "NONE"


class ReferralStatus(str, Enum):
    ACTIVE = "ACTIVE"
    EXPIRED = "EXPIRED"
    USED = "USED"


class MedicalSpecialty(str, Enum):
    CARDIOLOGY = "CARDIOLOGY"
    DERMATOLOGY = "DERMATOLOGY"
    GENERAL_PRACTICE = "GENERAL_PRACTICE"
    PEDIATRICS = "PEDIATRICS"
    ORTHOPEDICS = "ORTHOPEDICS"
    NEUROLOGY = "NEUROLOGY"
    GYNECOLOGY = "GYNECOLOGY"
    OPHTHALMOLOGY = "OPHTHALMOLOGY"


class Referral(BaseModel):
    specialty: MedicalSpecialty
    status: ReferralStatus


class PatientProfile(BaseModel):
    """The hydrated snapshot of the patient at inference time (NOT a DB row).

    Injected into every agent via Pydantic AI Dependency Injection (deps), so the
    prompt and tools can personalize on trusted backend context the model cannot
    spoof (e.g. `patient_identifier`, which flows to the MCP as the X-Patient-Id
    trusted header).
    """

    patient_identifier: str = Field(
        description="Unique system ID for the patient (e.g. 'PAT-001')."
    )
    name: Optional[str] = Field(
        default=None, description="The full legal name of the patient."
    )
    dob: Optional[str] = Field(default=None, description="Date of Birth (YYYY-MM-DD).")
    insurance_type: Optional[InsuranceType] = Field(
        default=None, description="Plan structure (HMO needs referrals; PPO is direct)."
    )
    insurance_payer: Optional[str] = Field(
        default=None, description="The entity financing care (e.g. BlueCross)."
    )
    active_referrals: List[Referral] = Field(
        default_factory=list, description="Active physician-approved referrals."
    )
    # Not persistent patient data: a rolling, plain-text snapshot of the recent
    # conversation, injected into the agents' prompts so they keep context/memory
    # across turns and across agents. Excluded from the model schema the LLM sees.
    recent_transcript: str = Field(default="", exclude=True)
    # The turn's "now" (human-readable), injected into the agents' prompts so they
    # resolve relative dates against a single shared clock. Not LLM-visible schema.
    current_datetime: str = Field(default="", exclude=True)
    # The same clock as an ISO date (YYYY-MM-DD), for prompts that need a bare
    # date for tool arguments. Derived from the SAME instant as current_datetime
    # so the two can never disagree (e.g. across midnight in another timezone).
    current_date: str = Field(default="", exclude=True)
