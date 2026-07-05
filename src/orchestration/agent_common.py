"""Policies and output validators shared by every LLM agent.

Single home for the cross-agent prompt policies (escalation as last resort,
topic-change signalling) and the validators that enforce them, so specialists
and the identification agent stop importing each other's privates.
"""

from __future__ import annotations

from typing import Any

from pydantic_ai import ModelRetry, RunContext

from src.orchestration.contracts import NeedsHumanEscalation
from src.orchestration.tool_results import tool_returned_success

# Shared escalation policy injected into every agent that can escalate. Escalation
# is a LAST RESORT: agents must first try to resolve obstacles WITH the patient
# instead of handing off to a human at the first hurdle. When escalation IS
# warranted, the case must be filed through the EHR (report_human_escalation) so
# a human gets a real, trackable case + link.
ESCALATION_INSTRUCTION = (
    "ESCALATION POLICY (LAST RESORT -- do NOT escalate eagerly):\n"
    "Escalating to a human is a LAST RESORT. Do NOT call report_human_escalation "
    "or return NeedsHumanEscalation just because you hit an obstacle (e.g. "
    "insurance not active, a missing referral, no matching slot, a policy "
    "requirement). Instead, STAY in the conversation: briefly explain the "
    "situation and ask the patient how they'd like to proceed (return "
    "NeedMoreInfo), offering concrete alternatives whenever possible.\n"
    "Escalate to a human ONLY when ONE of these is true:\n"
    "  (a) the patient EXPLICITLY asks to talk to / be contacted by a human or "
    "staff member; or\n"
    "  (b) it is a genuine dead-end that persists AFTER you already tried to "
    "resolve it with the patient (the same step failed repeatedly / redundantly), "
    "or a real emergency / clinical red flag.\n"
    "When (and ONLY when) escalation is truly warranted: FIRST call "
    "report_human_escalation(reported_name, reported_phone, "
    "reported_identification_number, initial_intent, failure_reason, patient_id, "
    "agent_notes) using the patient's demographics from the conversation (pass the "
    "patient_id you are acting for). THEN return NeedsHumanEscalation, filling "
    "escalation_id and view_url (copy view_url from the result's `detail_page_url`) "
    "from that tool's result. Never return "
    "NeedsHumanEscalation without calling report_human_escalation first."
)

# Shared topic-change policy for the specialists (Sticky-Routing exit). Without
# it, a patient who changes their mind mid-flow stays trapped in the locked
# specialist; OutOfScope lets the orchestrator release the lock and re-triage.
TOPIC_CHANGE_INSTRUCTION = (
    "TOPIC CHANGE (OutOfScope): if the patient's message is clearly a DIFFERENT "
    "request that does NOT belong to your specialty (e.g. they ask about a "
    "medication refill or costs while you are scheduling, or about booking a "
    "visit while you handle refills), return OutOfScope with a short reason. Do "
    "NOT try to answer it yourself, do NOT call tools for it, and do NOT return "
    "NeedMoreInfo about your own flow. NOT topic changes: acknowledgements "
    "('gracias', 'ok'), answers to YOUR questions, or refinements of the current "
    "request (e.g. a different date for the same appointment)."
)


def require_real_escalation(ctx: RunContext[Any], output):
    """Output validator: a NeedsHumanEscalation is only valid after a real
    report_human_escalation MCP call, so the patient-facing card has a live link."""
    if isinstance(output, NeedsHumanEscalation) and not tool_returned_success(
        ctx.messages, "report_human_escalation"
    ):
        raise ModelRetry(
            "Do NOT return NeedsHumanEscalation yet: you have not called "
            "report_human_escalation. Call it ONCE with the patient's demographics "
            "and patient_id, then return NeedsHumanEscalation with escalation_id and "
            "view_url filled from the tool result."
        )
    return output
