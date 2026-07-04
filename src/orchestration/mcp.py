"""EHR MCP wiring (Zero-Trust identity channel).

The agents reach the EHREngine MCP through a Pydantic AI `MCPToolset` that speaks
JSON-RPC over Streamable HTTP. The patient identity is injected on a TRUSTED
channel -- the `X-Patient-Id` HTTP header -- not as an LLM-supplied argument the
model could hallucinate or be prompt-injected into. The EHR server enforces that
the `patient_id` a tool is asked to operate on matches this header (defense in
depth), so both sides distrust the LLM for access control.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic_ai.mcp import MCPToolset

from src.config import get_settings


def build_ehr_toolset(patient_id: Optional[str] = None) -> MCPToolset:
    """Build a per-session EHR toolset.

    A fresh toolset per turn keeps each run a clean, leak-free MCP session (it is
    opened/closed via ``async with`` by the caller).

    When ``patient_id`` is given, the X-Patient-Id header scopes every call to that
    patient (Zero-Trust: the LLM cannot operate on another patient). When it is
    None (the identification step, before we know who the patient is), no header is
    sent -- only the lookup tool ``identify_patient`` is used there, which is not
    patient-scoped.
    """
    settings = get_settings()
    headers = {"X-Patient-Id": patient_id} if patient_id else None
    return MCPToolset(settings.ehr_mcp_url, headers=headers)


async def call_ehr_tool(
    tool_name: str, args: dict[str, Any], patient_id: Optional[str] = None
) -> Any:
    """Call a single EHR MCP tool deterministically (no LLM).

    Used by the orchestrator for control-flow tools (``check_pending_escalation``)
    and as a safety-net for ``report_human_escalation`` when there is no agent in
    the loop (e.g. the tool-less triage classifier, or a runtime failure).

    ``direct_call_tool`` opens/closes the MCP session itself and returns the tool's
    structured content. When ``patient_id`` is given the X-Patient-Id header scopes
    the call (Zero-Trust), matching how the agents reach the same server.
    """
    server = build_ehr_toolset(patient_id)
    return await server.direct_call_tool(tool_name, args)
