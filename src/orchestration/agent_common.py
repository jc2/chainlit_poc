"""Everything the LLM agents share, in one place.

Reading order for the sections below:
1. LLM wiring          — the one model every agent runs on (LiteLLM proxy).
2. EHR MCP wiring      — how tools reach EHREngine (Zero-Trust X-Patient-Id).
3. Retry policy        — which failures are transient and worth retrying.
4. Tool-result parsing — "did the tool really run and succeed?" helpers.
5. PatientProfile      — the typed deps injected into every agent.
6. TurnContext         — per-turn model/clock/transcript + milestone cards.
7. run_agent           — the single runner (timeout + retries) for all agents.
8. Prompt blocks       — shared clock + rolling-transcript prompt sections.
9. Policies            — cross-agent prompt policies and their validators.
"""

from __future__ import annotations

import ast
import asyncio
import json
from datetime import datetime
from functools import lru_cache
from typing import Any, Dict, Iterator, List, Optional

import httpx
import logfire
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.litellm import LiteLLMProvider

from src.config import get_settings
from src.orchestration.contracts import MilestoneCard, NeedsHumanEscalation

# ---------------------------------------------------------------------------
# 1. LLM wiring — the POC runs ONE fixed model (LLM_MODEL in .env) through the
#    Headroom LiteLLM proxy (default http://localhost:8787).
# ---------------------------------------------------------------------------
_MAX_TOKENS = 8192

# Connect must fail fast; read is uncapped so long agent runs aren't cut short —
# the wall-clock timeout lives in run_agent (asyncio.wait_for).
_http_client = httpx.AsyncClient(
    timeout=httpx.Timeout(connect=15.0, read=None, write=30.0, pool=10.0)
)


def _proxy_base_url() -> str:
    """Normalize the LiteLLM proxy URL for the OpenAI-compatible client."""
    url = get_settings().litellm_proxy_url.rstrip("/")
    return url if url.endswith("/v1") else f"{url}/v1"


@lru_cache(maxsize=1)
def get_model() -> OpenAIChatModel:
    provider = LiteLLMProvider(
        api_base=_proxy_base_url(),
        api_key=get_settings().litellm_api_key or "litellm-placeholder",
        http_client=_http_client,
    )
    return OpenAIChatModel(get_settings().llm_model, provider=provider)


def build_model_settings() -> OpenAIChatModelSettings:
    return OpenAIChatModelSettings(
        max_tokens=_MAX_TOKENS, temperature=get_settings().temperature
    )


# ---------------------------------------------------------------------------
# 2. EHR MCP wiring (Zero-Trust identity channel) — the patient identity is
#    injected on a TRUSTED channel, the X-Patient-Id HTTP header, not as an
#    LLM-supplied argument the model could hallucinate or be prompt-injected
#    into. The EHR server enforces that the patient_id a tool operates on
#    matches this header (defense in depth).
# ---------------------------------------------------------------------------
def build_ehr_toolset(patient_id: Optional[str] = None) -> MCPToolset:
    """Build a per-turn EHR toolset (opened/closed via ``async with`` by the
    caller, so each run is a clean, leak-free MCP session).

    When ``patient_id`` is given, the X-Patient-Id header scopes every call to
    that patient. When it is None (the identification step, before we know who
    the patient is), no header is sent -- only ``identify_patient`` is used
    there, which is not patient-scoped.
    """
    headers = {"X-Patient-Id": patient_id} if patient_id else None
    return MCPToolset(get_settings().ehr_mcp_url, headers=headers)


async def call_ehr_tool(
    tool_name: str, args: dict[str, Any], patient_id: Optional[str] = None
) -> Any:
    """Call a single EHR MCP tool deterministically (no LLM).

    Used by the orchestrator for control-flow tools (``check_pending_escalation``)
    and as a safety-net for ``report_human_escalation`` when there is no agent in
    the loop (e.g. the tool-less triage classifier, or a runtime failure).
    """
    with logfire.span(
        "call_ehr_tool (deterministic)",
        tool_name=tool_name,
        patient_id=patient_id,
        args=args,
    ):
        server = build_ehr_toolset(patient_id)
        return await server.direct_call_tool(tool_name, args)


# ---------------------------------------------------------------------------
# 3. Retry policy — which exceptions run_agent should retry.
# ---------------------------------------------------------------------------
# Substrings that mark a transient provider failure when the error arrives as a
# plain ``ModelAPIError`` (no HTTP status code). Some provider paths map
# 'overloaded_error' / 5xx to ``ModelAPIError`` instead of ``ModelHTTPError``, so a
# status-code-only check would miss them and (wrongly) escalate to a human.
_TRANSIENT_API_MARKERS = (
    "overloaded",
    "rate_limit",
    "rate limit",
    "service_unavailable",
    "service unavailable",
    "timeout",
    "timed out",
    "internal server error",
    "api_error",
    "502",
    "503",
    "504",
    "529",
)


def is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException, httpx.NetworkError)):
        return True
    # ModelHTTPError is a subclass of ModelAPIError, so check it first (status code).
    if isinstance(exc, ModelHTTPError):
        return exc.status_code in {408, 429, 500, 502, 503, 504, 529}
    if isinstance(exc, ModelAPIError):
        msg = (getattr(exc, "message", "") or str(exc)).lower()
        return any(marker in msg for marker in _TRANSIENT_API_MARKERS)
    return False


def is_structured_output_error(exc: BaseException) -> bool:
    """True when the model returned a malformed union envelope (e.g. kind='Need More Info')."""
    return isinstance(exc, (KeyError, ValidationError))


def should_retry_agent_call(exc: BaseException) -> bool:
    return is_retryable(exc) or is_structured_output_error(exc)


# ---------------------------------------------------------------------------
# 4. Tool-result parsing — MCP transports hand a tool result back as a dict, a
#    JSON string, or a Python-repr string depending on the hop. This is the ONE
#    place that parses those payloads, so the output validators' "did the tool
#    really run and succeed?" checks don't re-implement fragile sniffing.
# ---------------------------------------------------------------------------
def coerce_dict(content: Any) -> Optional[Dict[str, Any]]:
    """Best-effort coerce a tool-return payload into a dict."""
    if isinstance(content, dict):
        return content
    if isinstance(content, str):
        for parser in (json.loads, ast.literal_eval):
            try:
                value = parser(content)
            except (ValueError, SyntaxError, TypeError):
                continue
            if isinstance(value, dict):
                return value
    return None


def iter_tool_returns(messages: List[Any], tool_name: str) -> Iterator[ToolReturnPart]:
    """Yield every ToolReturnPart for ``tool_name`` in a message history."""
    for m in messages:
        for part in getattr(m, "parts", []):
            if isinstance(part, ToolReturnPart) and part.tool_name == tool_name:
                yield part


def tool_was_called(messages: List[Any], tool_name: str) -> bool:
    """True iff ``tool_name`` returned at least once in this history."""
    return next(iter_tool_returns(messages, tool_name), None) is not None


def tool_returned_success(messages: List[Any], tool_name: str) -> bool:
    """True iff some ``tool_name`` return in this history reports ``success=true``.

    Parses the payload into a dict when possible; falls back to a substring
    check only for string payloads that are neither JSON nor a Python literal.
    """
    for part in iter_tool_returns(messages, tool_name):
        content = getattr(part, "content", None)
        data = coerce_dict(content)
        if data is not None:
            if data.get("success") is True:
                return True
            continue
        text = (content if isinstance(content, str) else str(content)).lower()
        if '"success": true' in text or "'success': true" in text:
            return True
    return False


# ---------------------------------------------------------------------------
# 5. PatientProfile — trusted per-turn snapshot injected into every agent via
#    Pydantic AI deps.
# ---------------------------------------------------------------------------
class PatientProfile(BaseModel):
    """``patient_identifier`` comes from the backend (never the LLM) and flows to
    the MCP as the X-Patient-Id trusted header. The other fields are the turn's
    shared clock and rolling conversation memory, excluded from the LLM-visible
    schema (they are woven into the prompts instead)."""

    patient_identifier: str = Field(
        description="Unique system ID for the patient (e.g. 'PAT-001')."
    )
    recent_transcript: str = Field(default="", exclude=True)
    current_datetime: str = Field(default="", exclude=True)
    current_date: str = Field(default="", exclude=True)


# ---------------------------------------------------------------------------
# 6. TurnContext — everything one turn needs beyond the user message.
# ---------------------------------------------------------------------------
class TurnContext(BaseModel):
    """The resolved model + settings, the shared clock, the rolling transcript
    (cross-agent memory) and the milestone cards the turn produces for the UI.

    ``llm`` stays None in unit tests (the agents are monkeypatched, so no agent
    is ever built).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    llm: Any = None
    llm_settings: Any = None
    recent_transcript: str = ""
    current_datetime: str = ""
    current_date: str = ""
    cards: List[MilestoneCard] = Field(default_factory=list)

    @classmethod
    def for_turn(cls, recent_transcript: str = "") -> "TurnContext":
        """Build a live context: one instant for the whole turn, so every agent
        prompt derives the human-readable 'now' and the ISO date from the SAME
        clock (relative dates like 'tomorrow' can never disagree)."""
        now = datetime.now().astimezone()
        tz = now.strftime("%Z") or now.strftime("%z")
        stamp = now.strftime("%A, %Y-%m-%d %H:%M")
        return cls(
            llm=get_model(),
            llm_settings=build_model_settings(),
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


# ---------------------------------------------------------------------------
# 7. run_agent — the single runner every agent goes through.
# ---------------------------------------------------------------------------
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
                    model=ctx.llm,
                    model_settings=ctx.llm_settings,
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
# 8. Prompt blocks shared by every agent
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
# 9. Cross-agent policies + the validators that enforce them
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
