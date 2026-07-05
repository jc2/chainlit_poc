"""The Context Assembler (Reducer pattern), thin POC variant.

**Two kinds of memory in this system:**
1. `message_history` per agent — Pydantic AI's native log (tool calls + turns).
   Isolated per agent so triage never sees scheduling's tool traces.
2. `recent_transcript` — plain-text rolling summary injected into every prompt.
   Cheap cross-agent memory without sharing full histories.

This module is the seam where a future Event Sourcing reducer would hydrate
insurance/referrals into `PatientProfile`; today specialists read live data from MCP.
"""

from __future__ import annotations

from src.orchestration.models import PatientProfile


async def build_patient_profile(
    patient_identifier: str,
    recent_transcript: str = "",
    current_datetime: str = "",
    current_date: str = "",
) -> PatientProfile:
    """Build the per-turn patient snapshot injected into the agents as deps.

    Async on purpose: the future Event Sourcing implementation will await a DB
    read here, and keeping the signature async now avoids churn at every call
    site (the orchestrator already awaits it once per turn).

    ``recent_transcript`` is the rolling conversation context (memory) the agents
    weave into their prompts; it is not persistent patient data. ``current_datetime``
    (human-readable) and ``current_date`` (ISO) are the turn's shared 'now' for
    relative-date resolution, derived from one single instant.
    """
    return PatientProfile(
        patient_identifier=patient_identifier,
        recent_transcript=recent_transcript,
        current_datetime=current_datetime,
        current_date=current_date,
    )
