"""Shared plumbing for every LLM agent.

One home for everything the agents have in common: the per-turn ``TurnContext``,
the typed ``PatientProfile`` deps, the ``run_agent`` helper (timeout + retries),
the prompt blocks (shared clock, rolling transcript) and the cross-agent
policies with the validators that enforce them.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import logfire
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext

from src.config import get_settings
from src.orchestration.contracts import MilestoneCard, NeedsHumanEscalation
from src.orchestration.llm import build_model_settings, get_model
from src.orchestration.resilience import should_retry_agent_call
from src.orchestration.tool_results import tool_returned_success


class PatientProfile(BaseModel):
    """Trusted per-turn snapshot injected into every agent via Pydantic AI deps.

    ``patient_identifier`` comes from the backend (never the LLM) and flows to
    the MCP as the X-Patient-Id trusted header. The other fields are the turn's
    shared clock and rolling conversation memory, excluded from the LLM-visible
    schema (they are woven into the prompts instead).
    """

    patient_identifier: str = Field(
        description="Unique system ID for the patient (e.g. 'PAT-001')."
    )
    recent_transcript: str = Field(default="", exclude=True)
    current_datetime: str = Field(default="", exclude=True)
    current_date: str = Field(default="", exclude=True)


@dataclass
class TurnContext:
    """Everything one turn needs beyond the user message: the resolved model +
    settings, the shared clock, the rolling transcript (cross-agent memory) and
    the milestone cards the turn produces for the UI.

    ``model`` stays None in unit tests (the agents are monkeypatched, so no
    agent is ever built).
    """

    model: Any = None
    model_settings: Any = None
    recent_transcript: str = ""
    current_datetime: str = ""
    current_date: str = ""
    cards: list[MilestoneCard] = field(default_factory=list)

    @classmethod
    def for_turn(cls, recent_transcript: str = "") -> "TurnContext":
        """Build a live context: one instant for the whole turn, so every agent
        prompt derives the human-readable 'now' and the ISO date from the SAME
        clock (relative dates like 'tomorrow' can never disagree)."""
        now = datetime.now().astimezone()
        tz = now.strftime("%Z") or now.strftime("%z")
        stamp = now.strftime("%A, %Y-%m-%d %H:%M")
        return cls(
            model=get_model(),
            model_settings=build_model_settings(),
            recent_transcript=recent_transcript,
            current_datetime=f"{stamp} ({tz})" if tz else stamp,
            current_date=now.date().isoformat(),
        )

    def profile(self, patient_id: str) -> PatientProfile:
        """The patient snapshot handed to the agents as deps this turn."""
        return PatientProfile(
            patient_identifier=patient_id,
            recent_transcript=self.recent_transcript,
            current_datetime=self.current_datetime,
            current_date=self.current_date,
        )

    def add_card(self, kind: str, **props: Any) -> None:
        self.cards.append(MilestoneCard(kind=kind, props=props))


async def run_agent(
    agent: Agent,
    message: str,
    *,
    deps: Any,
    message_history: list,
    ctx: TurnContext,
) -> tuple[Any, list]:
    """Run one agent and return ``(typed_output, all_messages)``.

    Retries transient failures (timeouts, 429/5xx) and malformed structured-output
    envelopes (wrong union ``kind``) up to ``LLM_MAX_RETRIES``. Each attempt is
    capped by ``LLM_RUN_TIMEOUT_S`` wall-clock seconds. The run itself (model
    requests, tool calls, usage) is traced by the Logfire instrumentation.
    """
    settings = get_settings()
    last_exc: BaseException | None = None

    for attempt in range(1, settings.llm_max_retries + 1):
        try:
            result = await asyncio.wait_for(
                agent.run(
                    message,
                    deps=deps,
                    message_history=message_history,
                    model=ctx.model,
                    model_settings=ctx.model_settings,
                    retries=settings.llm_output_retries,
                ),
                timeout=settings.llm_run_timeout_s,
            )
            return result.output, result.all_messages()
        except BaseException as exc:
            if not should_retry_agent_call(exc) or attempt >= settings.llm_max_retries:
                raise
            last_exc = exc
            wait = settings.llm_retry_wait_s * attempt
            logfire.warn(
                "LLM retry {attempt}/{max_retries} after {error}; waiting {wait}s",
                attempt=attempt,
                max_retries=settings.llm_max_retries,
                error=type(exc).__name__,
                wait=wait,
            )
            await asyncio.sleep(wait)

    raise RuntimeError("LLM retries exhausted") from last_exc


# ---------------------------------------------------------------------------
# Prompt blocks shared by every agent
# ---------------------------------------------------------------------------
def build_datetime_block(current_datetime: str) -> str:
    """Format the turn's 'now' as a prompt block so every agent shares the SAME
    clock and can resolve relative dates ('today', 'tomorrow', 'this afternoon')
    without ever asking the patient what day it is."""
    if not current_datetime:
        return ""
    return (
        f"\nCURRENT DATE & TIME (the patient's 'now'): {current_datetime}. "
        "Use it as the reference for any relative date/time the patient mentions "
        "(e.g. 'today', 'tomorrow', 'this afternoon', 'next week', 'next Monday'). "
        "Never ask the patient what today's date is.\n"
    )


def build_transcript_block(recent_transcript: str) -> str:
    """Format the rolling conversation as a prompt block with an explicit
    instruction to USE it as memory (resolve references, don't re-ask)."""
    if not recent_transcript:
        return ""
    return (
        "\n\nThe RECENT CONVERSATION below is your memory of this chat. USE it: "
        "resolve references like 'this appointment', 'that visit', 'the same-day "
        "appointment we just booked', 'the medication we discussed', and NEVER ask "
        "the patient for information that is already present here.\n"
        "--- RECENT CONVERSATION (oldest first) ---\n"
        f"{recent_transcript}\n--- END ---"
    )


# ---------------------------------------------------------------------------
# Cross-agent policies + the validators that enforce them
# ---------------------------------------------------------------------------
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
