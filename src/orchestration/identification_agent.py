"""Front-desk Identification Agent (replaces the login).

**Agent-as-gatekeeper**: instead of session auth, an LLM collects demographics and
calls `identify_patient` via MCP. The EHR returns the trusted `patient_code` —
self-claimed ids are never accepted.

This is the smallest complete agent in the repo (one prompt, two toolsets, two
validators) — the best file to read FIRST to understand the agent anatomy.
See docs/walkthrough.md §4 for how the verified identity then travels through
the system on trusted channels.
"""

from __future__ import annotations

from typing import Any, List

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.mcp import MCPToolset

from src.orchestration.agent_common import (
    ESCALATION_INSTRUCTION,
    TurnContext,
    build_collab_toolset,
    build_datetime_block,
    build_ehr_toolset,
    build_transcript_block,
    require_real_escalation,
    run_agent,
    tool_returned_success,
)
from src.orchestration.contracts import IdentificationOutput, PatientIdentified, output_kind_hint

_SYSTEM_PROMPT = (
    f"{output_kind_hint(IdentificationOutput)}\n"
    "You are the front-desk identification step of a healthcare clinic's virtual "
    "assistant. Your ONLY goal at this stage is to securely establish WHO the "
    "patient is before any clinical action.\n"
    "ALWAYS write any patient-facing text in the SAME language the patient is "
    "using.\n"
    "Your available tools here are identify_patient plus the escalation workflow "
    "tools (list_workflows, start_workflow) — the latter ONLY for emergencies or "
    "a genuine dead-end, per the ESCALATION POLICY below.\n"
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
    f"{ESCALATION_INSTRUCTION}\n"
    "Never invent a patient code."
)


def _require_verified_identity(ctx: RunContext[None], output):
    """Output validator: a PatientIdentified is only valid if identify_patient was
    actually called and succeeded -- never on the patient's word alone."""
    if isinstance(output, PatientIdentified) and not tool_returned_success(
        ctx.messages, "identify_patient"
    ):
        raise ModelRetry(
            "Do NOT return PatientIdentified: you have not verified this patient via "
            "the identify_patient tool. Collect full name, phone number and "
            "identification number, then call identify_patient and only return "
            "PatientIdentified with the patient_code it returns. A code the patient "
            "typed is NOT acceptable proof."
        )
    return output


def create_identification_agent(
    model: Any,
    toolsets: List[MCPToolset],
    recent_transcript: str = "",
    current_datetime: str = "",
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
        toolsets=toolsets,
    )
    agent.output_validator(_require_verified_identity)
    agent.output_validator(require_real_escalation)
    return agent


async def process_identification_message(
    message: str,
    message_history: List[Any],
    ctx: TurnContext,
) -> tuple[IdentificationOutput, List[Any]]:
    """Pure interface for the Identification Agent.

    Opens an UNSCOPED EHR MCP session (no X-Patient-Id header yet -- we don't know
    the patient) so the agent can call identify_patient to resolve the code, plus
    the CollaborationWorkflow session so an emergency can still be escalated.
    """
    server = build_ehr_toolset(None)
    collab = build_collab_toolset()
    # The model comes from the tier registry ("identification" -> its tier),
    # unless the context carries an explicit override.
    agent = create_identification_agent(
        ctx.model_for("identification"), [server, collab],
        ctx.recent_transcript, ctx.current_datetime,
    )
    async with server, collab:
        return await run_agent(
            agent, message, deps=None, message_history=message_history, ctx=ctx
        )
