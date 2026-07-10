"""Shared helpers for integration tests against the LIVE MCPs (EHREngine +
CollaborationWorkflow).

Two robustness rules learned from real failures live here:

1. DISCOVER, don't hardcode. The EHR seed is synthetic and drifts (a patient
   loses a prescription, the availability window moves, insurance is random).
   Every test resolves its payer / medication / bookable date through the MCP
   first and skips when the seed cannot support the scenario.
2. CLEAN the escalation gate. An open (NEW) EHR case makes the orchestrator's
   pending gate block that patient in every later turn — including the next
   test run. Creating and resolving cases are staff actions with no MCP tool
   (escalations are FILED as CollaborationWorkflow instances now), so both
   reach the EHR's Django ORM inside its Docker container (best effort).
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
from src.orchestration.agent_common import call_collab_tool, call_ehr_tool, coerce_dict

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


def collab_reachable() -> bool:
    return _tcp_reachable(get_settings().collab_mcp_url, 80)


def litellm_ready() -> bool:
    return bool(os.getenv("LITELLM_API_KEY")) and _tcp_reachable(
        get_settings().litellm_proxy_url, 8787
    )


requires_env = pytest.mark.skipif(
    not litellm_ready() or not mcp_reachable() or not collab_reachable(),
    reason=(
        "needs LITELLM_API_KEY, reachable LiteLLM proxy, EHREngine MCP and "
        "CollaborationWorkflow MCP"
    ),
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


async def discover_refill_reference(seed: SeedPatient) -> Optional[str]:
    """An existing EHR refill request reference (public_id) for the patient,
    discovered via identify_patient's pending_refill_requests. New refills are
    delegated to the offline workflow now, so status checks need a reference
    that already exists in the EHR (e.g. from a completed workflow or old data)."""
    result = await call_ehr_tool(
        "identify_patient",
        {
            "name": seed.name,
            "phone_number": seed.phone,
            "identification_number": seed.identification_number,
        },
    )
    for refill in (result or {}).get("pending_refill_requests", []):
        if refill.get("public_id"):
            return str(refill["public_id"])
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
# CollaborationWorkflow discovery (deterministic MCP calls, no LLM)
# ---------------------------------------------------------------------------
async def get_workflow_instance(instance_id: str | int) -> Optional[dict]:
    """The full state of a workflow instance, or None when it does not exist.
    Used to verify that a WorkflowStarted/escalation card points at a REAL
    CollaborationWorkflow instance."""
    result = coerce_dict(
        await call_collab_tool("get_workflow_status", {"instance_id": int(instance_id)})
    )
    if not isinstance(result, dict) or not result.get("ok"):
        return None
    instance = result.get("instance")
    return instance if isinstance(instance, dict) else None


# ---------------------------------------------------------------------------
# Escalation gate management (EHR-side, via the Django ORM)
#
# Escalations are now FILED as CollaborationWorkflow instances, so the EHR has
# no MCP tool to create or resolve HumanEscalation records. The pending gate
# still guards EHR-side cases (created by staff or by workflow tasks), so the
# gate tests build that state directly in the EHR's database.
# ---------------------------------------------------------------------------
async def has_open_escalation(patient_id: str) -> bool:
    result = await call_ehr_tool(
        "check_pending_escalation", {"patient_id": patient_id}, patient_id
    )
    return bool(isinstance(result, dict) and result.get("has_pending"))


_CREATE_SNIPPET = (
    "from clinic.models import HumanEscalation\n"
    "esc = HumanEscalation.objects.create(patient_id={patient_id!r}, "
    "reported_name={name!r}, reported_phone={phone!r}, "
    "reported_identification_number={identification!r}, "
    "initial_intent={intent!r}, failure_reason={reason!r}, "
    "agent_notes='Created by tests/integration (safe to resolve).')\n"
    "print(esc.public_id)\n"
)


def file_escalation(seed: SeedPatient, *, intent: str, reason: str) -> str:
    """Create a real open (NEW) EHR case for a patient — the state a staff- or
    workflow-filed escalation leaves behind — so gate behavior can be tested
    without an LLM. Skips the test when docker/the container is unavailable."""
    snippet = _CREATE_SNIPPET.format(
        patient_id=seed.patient_id,
        name=seed.name,
        phone=seed.phone,
        identification=seed.identification_number,
        intent=intent,
        reason=reason,
    )
    proc = _django_shell(snippet)
    if proc is None or proc.returncode != 0:
        pytest.skip(
            f"could not create a test escalation for {seed.patient_id} "
            f"(is the '{EHR_CONTAINER}' docker container up?)"
        )
    return proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""


_RESOLVE_SNIPPET = (
    "from django.utils import timezone\n"
    "from clinic.models import HumanEscalation\n"
    "updated = HumanEscalation.objects.filter(patient__code__in={codes!r}, "
    "status='NEW').update(status='RESOLVED', resolved_at=timezone.now())\n"
    "print(f'resolved {{updated}} case(s)')\n"
)


def _django_shell(snippet: str) -> Optional[subprocess.CompletedProcess]:
    """Run a snippet in the EHR's Django shell inside its container. Returns
    None when docker or the container is unavailable."""
    try:
        return subprocess.run(
            [
                "docker", "exec", EHR_CONTAINER,
                "uv", "run", "python", "manage.py", "shell", "-c", snippet,
            ],
            capture_output=True,
            text=True,
            timeout=90,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def resolve_open_escalations(*patient_ids: str) -> bool:
    """Mark every open (NEW) case of the given patients RESOLVED via the EHR's
    Django shell inside its container. Best effort: returns False when docker or
    the container is unavailable (callers should then skip, not fail)."""
    proc = _django_shell(_RESOLVE_SNIPPET.format(codes=list(patient_ids)))
    return proc is not None and proc.returncode == 0
