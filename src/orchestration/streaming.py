"""Bridge from Pydantic AI's streaming graph to the `src.core` event contract.

Agentic concepts here:
- **Structured output**: agents return a Pydantic DTO (`result.output`), not free
  text. The orchestrator branches on the type — that's the A2A contract.
- **Tool loop**: Pydantic AI runs model → tool calls → model until the DTO is
  complete. We surface reasoning + tool events to the UI; the patient-facing text
  comes later from the DTO's `patient_reply` field.
- **No TextDelta**: streaming the model's draft text would race the final answer.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from pydantic_ai import Agent
from pydantic_ai.messages import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartStartEvent,
    ThinkingPart,
    ThinkingPartDelta,
)

from src.orchestration.resilience import should_retry_agent_call
from src.config import get_settings
from src.core import (
    AgentEvent,
    AgentStarted,
    ReasoningDelta,
    ReasoningFinished,
    ReasoningStarted,
    ToolFinished,
    ToolStarted,
)
from src.logging_setup import get_logger

log = get_logger(__name__)

EventSink = Callable[[AgentEvent], Awaitable[None]]

EHR_SERVER = "mcp://ehrengine"

# Rough chars-per-token ratio used to ESTIMATE extended-thinking tokens from the
# streamed reasoning text (Anthropic doesn't report them separately).
_CHARS_PER_TOKEN = 4

# Some models wrap their chain-of-thought in literal <thinking>...</thinking>
# tags even inside the native thinking block. Strip them so the reasoning step
# shows clean prose.
_THINK_TAG = re.compile(r"</?\s*(thinking|reasoning|antml:thinking)\s*>", re.IGNORECASE)


def _clean_reasoning(text: str) -> str:
    return _THINK_TAG.sub("", text)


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


def _format_tool_result(content: Any) -> str:
    """Render an MCP/tool result as pretty JSON when possible (dicts/lists come
    back as Python objects, which str() turns into ugly single-quoted reprs)."""
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except (ValueError, TypeError):
            return content
    try:
        return json.dumps(content, ensure_ascii=False, indent=2, default=str)
    except (TypeError, ValueError):
        return str(content)


@dataclass
class UsageAcc:
    """Accumulates token usage and tool-call counts across the (1-2) agent runs
    that can happen within a single orchestrated turn (triage + specialist)."""

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    requests: int = 0
    tool_calls: int = 0

    def add(self, usage: Any) -> None:
        details = getattr(usage, "details", None) or {}
        self.input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
        self.output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
        # Provider folds extended-thinking tokens into output_tokens and may not
        # report a separate reasoning count, so `details` often lacks it. We
        # estimate it from the streamed thinking text instead (see add_reasoning).
        self.reasoning_tokens += int(details.get("reasoning_tokens", 0) or 0)
        self.requests += int(getattr(usage, "requests", 1) or 1)

    def add_reasoning_chars(self, char_count: int) -> None:
        """Fold an estimate of the extended-thinking tokens for one run, derived
        from the streamed reasoning text (~4 chars/token). Approximate by design:
        the provider doesn't break thinking tokens out of output_tokens."""
        if char_count > 0:
            self.reasoning_tokens += char_count // _CHARS_PER_TOKEN


@dataclass
class TurnContext:
    """Everything an agent run needs beyond its own prompt/deps: the resolved
    model + settings, an optional UI event sink, and the shared usage accumulator.

    Threaded from the adapter through the orchestrator into each `process_*`. When
    `model` is None (unit tests with mocked specialists), no agent is ever built.
    """

    model: Any = None
    model_settings: Any = None
    # Settings for the cheap CLASSIFICATION agents (triage / identification): no
    # extended thinking, so they are fast and reliable for structured routing
    # output. The specialists keep `model_settings` (with thinking) for their
    # multi-step tool reasoning.
    fast_model_settings: Any = None
    event_sink: Optional[EventSink] = None
    usage: UsageAcc = field(default_factory=UsageAcc)
    # A compact, plain-text rolling transcript of the whole conversation, injected
    # into every agent's prompt so memory survives across agents and turns (the
    # typed message histories stay isolated for tool-call correctness).
    recent_transcript: str = ""
    # The turn's "now" (human-readable), computed once and injected into every
    # agent's prompt so they share a single clock for relative-date resolution.
    current_datetime: str = ""
    # The same instant as an ISO date (YYYY-MM-DD), for prompts/tools that need a
    # bare date. Always derived from the same clock as current_datetime.
    current_date: str = ""

    async def emit(self, event: AgentEvent) -> None:
        if self.event_sink is not None:
            await self.event_sink(event)


async def run_agent_streaming(
    agent: Agent,
    message: str,
    *,
    deps: Any,
    message_history: list,
    ctx: TurnContext,
    server_label: str = EHR_SERVER,
    agent_label: str = "",
    model_settings_override: Any = None,
) -> tuple[Any, list]:
    """Run one agent via `agent.iter`, streaming reasoning + tool events to the
    sink. Returns ``(typed_output, all_messages)``.

    Retries transient failures (timeouts, 429/5xx) and malformed structured-output
    envelopes (wrong union ``kind``) up to ``LLM_MAX_RETRIES``.
    Each attempt is capped by ``LLM_RUN_TIMEOUT_S`` wall-clock seconds.
    """
    settings = get_settings()
    last_exc: BaseException | None = None

    for attempt in range(1, settings.llm_max_retries + 1):
        try:
            return await asyncio.wait_for(
                _run_agent_streaming_once(
                    agent,
                    message,
                    deps=deps,
                    message_history=message_history,
                    ctx=ctx,
                    server_label=server_label,
                    agent_label=agent_label,
                    model_settings_override=model_settings_override,
                    output_retries=settings.llm_output_retries,
                ),
                timeout=settings.llm_run_timeout_s,
            )
        except BaseException as exc:
            if not should_retry_agent_call(exc) or attempt >= settings.llm_max_retries:
                raise
            last_exc = exc
            wait = settings.llm_retry_wait_s * attempt
            log.warning(
                "LLM retry | agent=%s | attempt=%d/%d | %s | waiting %.1fs",
                agent_label or "?",
                attempt,
                settings.llm_max_retries,
                type(exc).__name__,
                wait,
            )
            await asyncio.sleep(wait)

    raise RuntimeError("LLM retries exhausted") from last_exc


async def _run_agent_streaming_once(
    agent: Agent,
    message: str,
    *,
    deps: Any,
    message_history: list,
    ctx: TurnContext,
    server_label: str,
    agent_label: str,
    model_settings_override: Any,
    output_retries: int,
) -> tuple[Any, list]:
    """Single attempt: stream one agent.iter() graph to the event sink."""
    settings = model_settings_override or ctx.model_settings
    if agent_label:
        await ctx.emit(AgentStarted(agent=agent_label))
    log.info(
        "LLM call start | agent=%s | history=%d msgs | waiting on model...",
        agent_label or "?",
        len(message_history),
    )
    # Accumulate the streamed thinking characters across every model-request node
    # in this run, so we can estimate the extended-thinking tokens the provider
    # bundles into output_tokens (and would otherwise be invisible in the UI).
    reasoning_chars = 0
    async with agent.iter(
        message,
        deps=deps,
        message_history=message_history,
        model=ctx.model,
        model_settings=settings,
        retries=output_retries,
    ) as run:
        async for node in run:
            # ---- model is thinking / drafting the structured output ----
            if Agent.is_model_request_node(node):
                reasoning_open = False
                async with node.stream(run.ctx) as stream:
                    async for event in stream:
                        if isinstance(event, PartStartEvent):
                            part = event.part
                            if isinstance(part, ThinkingPart):
                                await ctx.emit(ReasoningStarted())
                                reasoning_open = True
                                if part.content:
                                    reasoning_chars += len(part.content)
                                    await ctx.emit(
                                        ReasoningDelta(delta=_clean_reasoning(part.content))
                                    )
                        elif isinstance(event, PartDeltaEvent):
                            delta = event.delta
                            if isinstance(delta, ThinkingPartDelta) and delta.content_delta:
                                if not reasoning_open:
                                    await ctx.emit(ReasoningStarted())
                                    reasoning_open = True
                                reasoning_chars += len(delta.content_delta)
                                await ctx.emit(
                                    ReasoningDelta(delta=_clean_reasoning(delta.content_delta))
                                )
                if reasoning_open:
                    await ctx.emit(ReasoningFinished())

            # ---- tools (MCP + any local) are executing ----
            elif Agent.is_call_tools_node(node):
                async with node.stream(run.ctx) as stream:
                    async for event in stream:
                        if isinstance(event, FunctionToolCallEvent):
                            ctx.usage.tool_calls += 1
                            log.info(
                                "TOOL call -> %s(%s) [%s]",
                                event.part.tool_name,
                                event.part.args,
                                server_label,
                            )
                            await ctx.emit(
                                ToolStarted(
                                    call_id=event.part.tool_call_id,
                                    name=event.part.tool_name,
                                    args=event.part.args,
                                    server=server_label,
                                )
                            )
                        elif isinstance(event, FunctionToolResultEvent):
                            part = event.part
                            content = _format_tool_result(getattr(part, "content", part))
                            log.info("TOOL result <- %s", content[:200])
                            await ctx.emit(
                                ToolFinished(
                                    call_id=getattr(part, "tool_call_id", ""),
                                    result=content,
                                )
                            )

    ctx.usage.add(run.usage)
    ctx.usage.add_reasoning_chars(reasoning_chars)
    result = run.result
    log.info("LLM call done | output=%s", type(result.output).__name__)
    return result.output, result.all_messages()
