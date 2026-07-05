"""Inbound Router and Clinical Triage Agent.

**Classification agent**: NL → `TriageIntent` + urgency. No MCP tools — it only
decides WHERE to route, not WHAT to do. Urgency > 3 escalates to human before any
specialist runs (safety gate).
"""

from __future__ import annotations

import re
from typing import Any, List, Union

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext

from src.orchestration.contracts import (
    NeedMoreInfo,
    NeedsHumanEscalation,
    TriageIntent,
    output_kind_hint,
)
from src.orchestration.models import PatientProfile
from src.orchestration.streaming import (
    TurnContext,
    build_datetime_block,
    build_transcript_block,
    run_agent_streaming,
)


class TriageResult(BaseModel):
    intent: TriageIntent = Field(description="The primary intent of the patient.")
    urgency_level: int = Field(
        description="Urgency scale from 1 (lowest) to 5 (highest).", ge=1, le=5
    )
    extracted_symptoms: List[str] = Field(
        default_factory=list,
        description="Symptoms mentioned by the patient. Empty if none.",
    )
    provider_specialty_needed: str = Field(
        description="Specialty needed, e.g. 'Cardiology', 'General Practice', or 'None'.",
    )


TriageOutput = Union[TriageResult, NeedMoreInfo, NeedsHumanEscalation]

# Cost/coverage questions must route to the billing specialist (MCP tools), never
# be answered here — triage has no EHR access.
#
# High-PRECISION fast-path only: unambiguous cost/coverage nouns or explicit
# "how much..." question shapes. Weak standalone markers (pagar/pay/caro/barato/
# expensive) are deliberately NOT matched — "ya no quiero pagar la cita" is a
# cancellation, not a billing question. Borderline phrasings fall through to the
# triage LLM, whose prompt + output validator still route them to BILLING_QUESTION.
_BILLING_QUESTION_RE = re.compile(
    r"(?:"
    r"\b(?:costo?s?|precio|copago|copay|cobertura|coverage|deducible|deductible|"
    r"out[- ]of[- ]pocket)\b"
    r"|(?:cu[aá]nt[oa]s?|qu[eé]\s+tan)\s+(?:me\s+|te\s+|le\s+|nos\s+)?"
    r"(?:cuesta|cuestan|costar[ií]a|costoso|vale|valen|valdr[ií]a|sale|saldr[ií]a|"
    r"cobra|cobran|cobrar[ií]an)"
    r"|\bhow\s+much\b.*\b(?:cost|pay|charge)\b"
    r"|\bcu[aá]nto\s+(?:tengo|tendr[ií]a|habr[ií]a)\s+que\s+pagar\b"
    r")",
    re.IGNORECASE,
)

# Router claiming dollar amounts or copays without tools = hallucination.
_FABRICATED_BILLING_RE = re.compile(
    r"(?:"
    r"\$\s*\d+|\d+\s*(?:USD|usd|dólares|dolares)"
    r"|(?:tu|your)\s+(?:copago|copay|costo|cost)\s+(?:es|is|ser[ií]a)"
    r"|copago\s+(?:de|for|es|is)\s+\$?\d+"
    r")",
    re.IGNORECASE,
)


def looks_like_billing_question(message: str) -> bool:
    return bool(_BILLING_QUESTION_RE.search(message))


def _last_user_message(messages: list) -> str:
    for msg in reversed(messages):
        for part in reversed(getattr(msg, "parts", [])):
            if getattr(part, "part_kind", None) == "user-prompt":
                content = part.content
                return content if isinstance(content, str) else str(content)
    return ""


def _require_router_discipline(ctx: RunContext[PatientProfile], output):
    """Triage is a classifier only — it must not answer billing or invent costs."""
    user_msg = _last_user_message(ctx.messages)

    if looks_like_billing_question(user_msg):
        if isinstance(output, NeedMoreInfo):
            raise ModelRetry(
                "This is a BILLING_QUESTION. Do NOT return NeedMoreInfo asking for "
                "insurance or stating costs/copays — you have NO billing tools. "
                "Return TriageResult with intent=BILLING_QUESTION immediately. "
                "Set provider_specialty_needed from RECENT CONVERSATION (e.g. "
                "Neurology if they booked a neurologist). urgency_level=1."
            )
        if isinstance(output, TriageResult) and output.intent != TriageIntent.BILLING_QUESTION:
            raise ModelRetry(
                "The patient is asking about cost/coverage. Return TriageResult with "
                "intent=BILLING_QUESTION (not "
                f"{output.intent.value}). Do not answer the cost yourself."
            )

    if isinstance(output, NeedMoreInfo) and _FABRICATED_BILLING_RE.search(
        output.clarification_question
    ):
        raise ModelRetry(
            "You are a ROUTER with NO billing data. Never invent copays, dollar "
            "amounts, or insurance details. For cost questions return "
            "TriageResult(BILLING_QUESTION). Otherwise ask a simple clarifying "
            "question without stating any prices."
        )
    return output


def create_triage_agent(model: Any) -> Agent[PatientProfile, TriageOutput]:
    agent: Agent[PatientProfile, TriageOutput] = Agent(
        model,
        deps_type=PatientProfile,
        output_type=TriageOutput,  # type: ignore[arg-type]
    )

    @agent.system_prompt
    def build_system_prompt(ctx) -> str:  # ctx: RunContext[PatientProfile]
        profile: PatientProfile = ctx.deps
        who = profile.name or "a patient"
        prompt = (
            "You are an AI Inbound Router and Clinical Triage agent for a healthcare "
            f"clinic. You are speaking with {who} (patient id: {profile.patient_identifier}).\n"
        )
        if profile.insurance_type and profile.insurance_type.value != "NONE":
            prompt += f"They have a {profile.insurance_type.value} plan. "
        if profile.active_referrals:
            refs = ", ".join(f"{r.specialty.value} ({r.status.value})" for r in profile.active_referrals)
            prompt += f"They have active referrals for: {refs}. "
        prompt += (
            f"\n{output_kind_hint(TriageOutput)}\n"
            "ALWAYS write any patient-facing text in the SAME language the patient "
            "is using.\n"
            "YOU ARE A ROUTER ONLY. You have NO tools and NO access to insurance, "
            "costs, or EHR data. NEVER state copays, dollar amounts, coverage "
            "details, or whether insurance is 'in the system'. NEVER ask for "
            "insurance/payer on cost questions — the billing specialist looks that "
            "up via MCP.\n"
            "Parse the patient's natural-language message into a structured result. "
            "Classify the intent as one of: SCHEDULING (book/cancel/reschedule an "
            "appointment), REFILL (medication refill or checking refill status / "
            "whether a refill was approved), BILLING_QUESTION (cost, "
            "price, copay, coverage, out-of-pocket — including follow-ups like "
            "'how much would this appointment cost?'), SAME_DAY_SICK (feeling sick "
            "and wants to be seen today), or OTHER. Estimate urgency_level from 1 "
            "to 5.\n"
            "ACKNOWLEDGEMENTS & SMALL TALK (critical): if the message is just a "
            "greeting, thanks, or a closing acknowledgement with NO new actionable "
            "request (e.g. 'gracias', 'thank you', 'ok', 'perfecto', 'listo', "
            "'de acuerdo'), classify intent=OTHER. NEVER route an acknowledgement to "
            "SCHEDULING/REFILL/etc., and never re-trigger a task that the RECENT "
            "CONVERSATION shows was already completed (e.g. an appointment that was "
            "just booked).\n"
            "BILLING_QUESTION routing (critical): if the patient asks about cost, "
            "price, copay, or coverage — even as a follow-up after booking — "
            "return TriageResult with intent=BILLING_QUESTION immediately. Set "
            "provider_specialty_needed from RECENT CONVERSATION (e.g. 'Neurology' "
            "if they booked a neurologist). Do NOT return NeedMoreInfo to collect "
            "insurance.\n"
            "Use RECENT CONVERSATION for context (specialty, symptoms, insurance "
            "already mentioned). Do not contradict facts visible there.\n"
            "NeedMoreInfo is ONLY for when you truly cannot classify intent or "
            "urgency (not for billing). Ask one short question — never invent data.\n"
            "SAFETY: if urgency_level is above 3 (e.g. chest pain, severe bleeding, "
            "difficulty breathing, stroke signs, suicidal ideation), you MUST return "
            "NeedsHumanEscalation (with a calm patient_reply in the patient's language "
            "telling them you are connecting them to a human) -- do not classify it as "
            "a normal intent."
        )
        prompt += build_datetime_block(profile.current_datetime)
        prompt += build_transcript_block(profile.recent_transcript)
        return prompt

    agent.output_validator(_require_router_discipline)
    return agent


async def process_triage_message(
    patient_id: str,
    message: str,
    message_history: List[Any],
    ctx: TurnContext,
    profile: PatientProfile,
) -> tuple[TriageOutput, List[Any]]:
    """Pure interface for the Triage Agent. UI-agnostic; streams via ``ctx``."""
    agent = create_triage_agent(ctx.model)
    return await run_agent_streaming(
        agent,
        message,
        deps=profile,
        message_history=message_history,
        ctx=ctx,
        agent_label="Triage",
        model_settings_override=ctx.fast_model_settings,
    )
