"""Shared helpers for integration tests against the LIVE EHREngine MCP.

Two robustness rules learned from real failures live here:

1. DISCOVER, don't hardcode. The EHR seed is synthetic and drifts (a patient
   loses a prescription, the availability window moves, insurance is random).
   Every test resolves its payer / medication / bookable date through the MCP
   first and skips when the seed cannot support the scenario.
2. CLEAN the escalation gate. A failed or intentional escalation files a REAL
   open (NEW) case, and the orchestrator's pending gate then blocks that patient
   in every later turn — including the next test run. Resolution is a staff
   action with no MCP tool, so we reach the EHR's Django ORM inside its Docker
   container (best effort).
"""

from __future__ import annotations

import os
import socket
import subprocess
from datetime import date, timedelta
from typing import Any, Optional
from urllib.parse import urlparse

import pytest
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict

from src.config import get_settings
from src.orchestration.agent_common import call_ehr_tool

load_dotenv()

# The docker-compose service running the EHREngine Django app.
EHR_CONTAINER = os.getenv("EHR_CONTAINER", "ehrengine-app-1")


# ---------------------------------------------------------------------------
# Environment gate: these tests spend LLM tokens and need live services.
# ---------------------------------------------------------------------------
def _tcp_reachable(url: str, default_port: int) -> bool:
    parsed = urlparse(url)
    host, port = parsed.hostname or "127.0.0.1", parsed.port or default_port
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def mcp_reachable() -> bool:
    return _tcp_reachable(get_settings().ehr_mcp_url, 80)


def litellm_ready() -> bool:
    return bool(os.getenv("LITELLM_API_KEY")) and _tcp_reachable(
        get_settings().litellm_proxy_url, 8787
    )


requires_env = pytest.mark.skipif(
    not litellm_ready() or not mcp_reachable(),
    reason="needs LITELLM_API_KEY, reachable LiteLLM proxy, and EHREngine MCP",
)


# ---------------------------------------------------------------------------
# Seed identities (EHREngine `seed_data`): what the front desk verifies against.
# ---------------------------------------------------------------------------
class SeedPatient(BaseModel):
    model_config = ConfigDict(frozen=True)

    patient_id: str
    name: str
    phone: str
    identification_number: str

    @property
    def demographics(self) -> dict[str, str]:
        """The reported_* snapshot the orchestrator captures at identification,
        needed for the deterministic escalation filing to create a real case."""
        return {
            "reported_name": self.name,
            "reported_phone": self.phone,
            "reported_identification_number": self.identification_number,
        }


JOHN = SeedPatient(
    patient_id="PAT-001", name="John Smith", phone="555-0101",
    identification_number="ID-100001",
)
ROBERT = SeedPatient(
    patient_id="PAT-003", name="Robert Johnson", phone="555-0103",
    identification_number="ID-100003",
)
SEED_PATIENTS = (JOHN, ROBERT)


# ---------------------------------------------------------------------------
# Seed discovery (deterministic MCP calls, no LLM)
# ---------------------------------------------------------------------------
async def discover_payer(patient_id: str) -> Optional[str]:
    """An insurance payer the patient is actually eligible with."""
    payers = await call_ehr_tool("list_insurance_payers", {}, patient_id)
    for payer in (payers or {}).get("payers", []):
        result = await call_ehr_tool(
            "verify_insurance_eligibility",
            {"patient_id": patient_id, "payer_id": payer["code"]},
            patient_id,
        )
        if isinstance(result, dict) and result.get("eligible"):
            return result["payer"]["name"]
    return None


async def discover_prescription(patient_id: str, *, controlled: bool) -> Optional[str]:
    """An ACTIVE medication whose refill the EHR will auto-APPROVE
    (``controlled=False``) or route to provider review (``controlled=True``)."""
    listing = await call_ehr_tool(
        "list_patient_prescriptions", {"patient_id": patient_id}, patient_id
    )
    for rx in (listing or {}).get("prescriptions", []):
        if rx.get("status") != "ACTIVE":
            continue
        if controlled:
            if rx.get("is_controlled_substance"):
                return rx.get("medication")
        elif not rx.get("is_controlled_substance") and (rx.get("refills_remaining") or 0) > 0:
            return rx.get("medication")
    return None


async def discover_bookable_date(
    patient_id: str, specialty: str = "GENERAL_PRACTICE", days_ahead: int = 7
) -> Optional[str]:
    """First date from today onward with open slots for the specialty. The seed's
    availability window is narrow and moves, so a hardcoded date silently yields
    'no availability' and the agent (correctly, but confusingly) cannot book."""
    for offset in range(days_ahead + 1):
        day = (date.today() + timedelta(days=offset)).isoformat()
        availability = await call_ehr_tool(
            "check_provider_availability",
            {"medical_specialty": specialty, "date": day},
            patient_id,
        )
        if (availability or {}).get("available_slots"):
            return day
    return None


# ---------------------------------------------------------------------------
# Escalation gate management
# ---------------------------------------------------------------------------
async def has_open_escalation(patient_id: str) -> bool:
    result = await call_ehr_tool(
        "check_pending_escalation", {"patient_id": patient_id}, patient_id
    )
    return bool(isinstance(result, dict) and result.get("has_pending"))


async def file_escalation(seed: SeedPatient, *, intent: str, reason: str) -> str:
    """Create a real open case for a patient — the state a failed flow (or an
    emergency) leaves behind — so gate behavior can be tested without an LLM."""
    result = await call_ehr_tool(
        "report_human_escalation",
        {
            **seed.demographics,
            "initial_intent": intent,
            "failure_reason": reason,
            "patient_id": seed.patient_id,
            "agent_notes": "Created by tests/integration (safe to resolve).",
        },
        seed.patient_id,
    )
    assert isinstance(result, dict) and result.get("success"), (
        f"could not file a test escalation for {seed.patient_id}: {result}"
    )
    return str(result.get("escalation_id") or "")


_RESOLVE_SNIPPET = (
    "from django.utils import timezone\n"
    "from clinic.models import HumanEscalation\n"
    "updated = HumanEscalation.objects.filter(patient__code__in={codes!r}, "
    "status='NEW').update(status='RESOLVED', resolved_at=timezone.now())\n"
    "print(f'resolved {{updated}} case(s)')\n"
)


def resolve_open_escalations(*patient_ids: str) -> bool:
    """Mark every open (NEW) case of the given patients RESOLVED via the EHR's
    Django shell inside its container. Best effort: returns False when docker or
    the container is unavailable (callers should then skip, not fail)."""
    snippet = _RESOLVE_SNIPPET.format(codes=list(patient_ids))
    try:
        proc = subprocess.run(
            [
                "docker", "exec", EHR_CONTAINER,
                "uv", "run", "python", "manage.py", "shell", "-c", snippet,
            ],
            capture_output=True,
            text=True,
            timeout=90,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0
