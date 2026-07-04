"""Front-desk Identification Agent (replaces the login).

**Agent-as-gatekeeper**: instead of session auth, an LLM collects demographics and
calls `identify_patient` via MCP. The EHR returns the trusted `patient_code` —
self-claimed ids are never accepted.
"""

from __future__ import annotations

from typing import Any, List

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import ToolReturnPart

from src.logging_setup import get_logger
from src.orchestration.contracts import IdentificationOutput, PatientIdentified, output_kind_hint
from src.orchestration.mcp import build_ehr_toolset
from src.orchestration.specialists import _ESCALATION_INSTRUCTION, _require_real_escalation
from src.orchestration.streaming import (
    TurnContext,
    build_datetime_block,
    build_transcript_block,
    run_agent_streaming,
)

log = get_logger(__name__)

_SYSTEM_PROMPT = (
    f"{output_kind_hint(IdentificationOutput)}\n"
    "You are the front-desk identification step of a healthcare clinic's virtual "
    "assistant. Your ONLY goal at this stage is to securely establish WHO the "
    "patient is before any clinical action.\n"
    "ALWAYS write any patient-facing text in the SAME language the patient is "
    "using.\n"
    "Your available tools here are identify_patient and report_human_escalation.\n"
    "IDENTITY POLICY (strict):\n"
    "- NEVER trust a patient-claimed code (e.g. if they say 'I am PAT-001'). Codes "
    "are not proof of identity. You MUST verify against the clinic's records.\n"
    "- To verify, you need THREE fields: full name, phone number, and "
    "identification number (government/clinic ID). Politely collect whichever are "
    "missing (you may ask for them together).\n"
    "- Once you have all three, call identify_patient(name, phone_number, "
    "identification_number).\n"
    "- If it returns success=true, return PatientIdentified with patient_id set to "
    "the EXACT patient_code from the tool result (never one the patient typed), "
    "patient_name set to the patient_name from the result, and a short, warm "
    "patient_reply confirming you found them and asking how you can help.\n"
    "- If it returns success=false, return NeedMoreInfo explaining (kindly) that the "
    "details didn't match and asking them to re-check name/phone/ID.\n"
    "- If you are still missing any of the three fields, return NeedMoreInfo asking "
    "for the missing ones. Greet the patient warmly on the first turn.\n"
    "EMERGENCY: if the patient describes a medical emergency (chest pain, difficulty "
    "breathing, severe bleeding, stroke signs, suicidal ideation, etc.), do NOT ask "
    "for identity: return NeedsHumanEscalation with a calm patient_reply telling them "
    "you are connecting them to a human/emergency line.\n"
    f"{_ESCALATION_INSTRUCTION}\n"
    "Never invent a patient code."
)


def _identify_succeeded(messages: list) -> bool:
    """True iff identify_patient actually returned success in this run. Guards
    against accepting an identity that was never verified against the EHR."""
    for m in messages:
        for part in getattr(m, "parts", []):
            if isinstance(part, ToolReturnPart) and part.tool_name == "identify_patient":
                content = part.content
                text = content if isinstance(content, str) else str(content)
                if '"success": true' in text.lower() or "'success': true" in text.lower():
                    return True
    return False


def _require_verified_identity(ctx: RunContext[None], output):
    """Output validator: a PatientIdentified is only valid if identify_patient was
    actually called and succeeded -- never on the patient's word alone."""
    if isinstance(output, PatientIdentified) and not _identify_succeeded(ctx.messages):
        raise ModelRetry(
            "Do NOT return PatientIdentified: you have not verified this patient via "
            "the identify_patient tool. Collect full name, phone number and "
            "identification number, then call identify_patient and only return "
            "PatientIdentified with the patient_code it returns. A code the patient "
            "typed is NOT acceptable proof."
        )
    return output


def create_identification_agent(
    model: Any, server: MCPToolset, recent_transcript: str = "", current_datetime: str = ""
) -> Agent[None, IdentificationOutput]:
    prompt = (
        _SYSTEM_PROMPT
        + build_datetime_block(current_datetime)
        + build_transcript_block(recent_transcript)
    )
    agent: Agent[None, IdentificationOutput] = Agent(
        model,
        output_type=IdentificationOutput,  # type: ignore[arg-type]
        system_prompt=prompt,
        toolsets=[server],
    )
    agent.output_validator(_require_verified_identity)
    agent.output_validator(_require_real_escalation)
    return agent


async def process_identification_message(
    message: str,
    message_history: List[Any],
    ctx: TurnContext,
) -> tuple[IdentificationOutput, List[Any]]:
    """Pure interface for the Identification Agent.

    Opens an UNSCOPED EHR MCP session (no X-Patient-Id header yet -- we don't know
    the patient) so the agent can call identify_patient to resolve the code.
    """
    server = build_ehr_toolset(None)
    agent = create_identification_agent(
        ctx.model, server, ctx.recent_transcript, ctx.current_datetime
    )
    log.info("IDENTIFICATION: opening EHR MCP session (unscoped)...")
    async with server:
        return await run_agent_streaming(
            agent,
            message,
        deps=None,
        message_history=message_history,
        ctx=ctx,
        agent_label="Identification",
        model_settings_override=ctx.fast_model_settings,
    )
