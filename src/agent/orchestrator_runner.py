"""AgentRunner adapter over the agentic orchestration.

Hexagonal seam: orchestration speaks typed DTOs; the UI speaks `AgentEvent`.
This class is the only place that knows both.

Agentic pattern — async event bridge: `run_turn` is one awaitable but may run 1–2
LLM agents sequentially. Each agent pushes fine-grained events (reasoning, tool
calls) into `TurnContext.event_sink` while running. We wire that sink to an
`asyncio.Queue` and yield from it concurrently with the driver task, so the UI
streams progress without the orchestrator knowing about Chainlit.
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime
from typing import Any, AsyncIterator

from src.agent.llm import AVAILABLE_MODELS, DEFAULT_MODEL, build_model_settings, get_model
from src.agent.pricing import estimate_cost
from src.agent.runner import AgentRunner
from src.core import (
    AgentEvent,
    ConversationTurn,
    CostBreakdown,
    ModelInfo,
    RunFailed,
    RunFinished,
    RunOptions,
    RunStarted,
    TokenUsage,
    TurnMetrics,
)
from src.logging_setup import get_logger
from src.orchestration import OrchestrationState, TurnInput, run_turn
from src.orchestration.streaming import TurnContext, UsageAcc

log = get_logger(__name__)

# Sentinel object placed in the queue to signal to the consumer loop
# that the orchestrator driver task has finished (either successfully or with an error),
# allowing the async generator to cleanly exit the listening loop.
_SENTINEL = object()

# How many recent messages to weave into the agents' prompts as memory.
_TRANSCRIPT_LIMIT = 20


def _format_transcript(history: list[ConversationTurn]) -> str:
    recent = history[-_TRANSCRIPT_LIMIT:]
    return "\n".join(f"{t.role}: {t.content}" for t in recent)


def _format_now(now: datetime) -> str:
    """Human-readable local 'now' (weekday, date, time + tz) injected into every
    agent's prompt this turn so they share one clock for relative-date math."""
    tz = now.strftime("%Z") or now.strftime("%z")
    stamp = now.strftime("%A, %Y-%m-%d %H:%M")
    return f"{stamp} ({tz})" if tz else stamp


class OrchestratorRunner(AgentRunner):
    """Runs the triage/specialist orchestration and streams it as `AgentEvent`s."""

    @property
    def models(self) -> list[ModelInfo]:
        return [
            ModelInfo(
                id=m["name"],
                label=m["label"],
                description=m["description"],
                supports_reasoning=m["reasoning"],
                is_default=(m["name"] == DEFAULT_MODEL),
            )
            for m in AVAILABLE_MODELS
        ]

    def _build_metrics(self, model: str, usage: UsageAcc, elapsed: float) -> TurnMetrics:
        # Reasoning tokens are an ESTIMATE from the streamed thinking text and are
        # a subset of output_tokens; clamp so the answer slice never goes negative.
        reasoning = min(usage.reasoning_tokens, usage.output_tokens)
        text_tokens = max(usage.output_tokens - reasoning, 0)
        c = estimate_cost(model, usage.input_tokens, usage.output_tokens)
        return TurnMetrics(
            model=model,
            usage=TokenUsage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                reasoning_tokens=reasoning,
                text_tokens=text_tokens,
            ),
            cost=CostBreakdown(
                input_usd=c["input_usd"],
                output_usd=c["output_usd"],
                total_usd=c["total_usd"],
                price_input_per_1m=c["price_input_1m"],
                price_output_per_1m=c["price_output_1m"],
            ),
            latency_s=round(elapsed, 2),
            requests=usage.requests,
            tool_calls=usage.tool_calls,
        )

    async def run(
        self,
        user_message: str,
        history: list[ConversationTurn],  # unused: memory lives in `state`
        options: RunOptions,
        state: OrchestrationState | None = None,
    ) -> AsyncIterator[AgentEvent]:
        yield RunStarted(model=options.model)

        st: OrchestrationState = state or OrchestrationState()

        queue: asyncio.Queue = asyncio.Queue()

        async def sink(event: AgentEvent) -> None:
            """Receives events from the orchestrator and puts them in the queue for real-time streaming."""
            await queue.put(event)

        # One instant for the whole turn: every agent prompt derives both the
        # human-readable 'now' and the ISO date from it (single shared clock).
        now = datetime.now().astimezone()

        ctx = TurnContext(
            model=get_model(options.model),
            # Specialists use MCP tools; Anthropic forbids extended thinking with
            # forced tool_choice, so keep thinking off for this settings object.
            model_settings=build_model_settings(
                options.reasoning_effort, options.temperature, for_tool_agent=True
            ),
            # Classification agents (triage/identification) run WITHOUT extended
            # thinking: faster and far more reliable for structured routing output
            # (avoids the slow/looping thinking we saw on these simple steps).
            fast_model_settings=build_model_settings("off", options.temperature),
            event_sink=sink,
            usage=UsageAcc(),
            recent_transcript=_format_transcript(history),
            current_datetime=_format_now(now),
            current_date=now.date().isoformat(),
        )

        turn_input = TurnInput.from_state(user_message, st)

        result: dict[str, Any] = {}

        async def driver() -> None:
            try:
                result["out"] = await run_turn(turn_input, ctx)
            except Exception as exc:  # noqa: BLE001 - surface as a RunFailed event
                log.exception("run_turn FAILED: %s", exc)
                result["err"] = exc
            finally:
                await queue.put(_SENTINEL)

        log.info("RUN start | model=%s | effort=%s", options.model, options.reasoning_effort)
        start = time.time()
        task = asyncio.create_task(driver())
        try:
            while True:
                event = await queue.get()
                if event is _SENTINEL:
                    break
                yield event
        finally:
            await task

        if "err" in result:
            yield RunFailed(error=str(result["err"]))
            return

        out = result["out"]
        # Persist the new orchestration state back into the caller's object so the
        # next turn resumes the identity, Sticky-Routing lock and isolated histories.
        out.apply_to(st)

        elapsed = time.time() - start
        log.info(
            "RUN done | %.1fs | tools=%d | in=%d out=%d tok | $%.6f",
            elapsed,
            ctx.usage.tool_calls,
            ctx.usage.input_tokens,
            ctx.usage.output_tokens,
            self._cost_total(options.model, ctx.usage),
        )
        metrics = self._build_metrics(options.model, ctx.usage, elapsed)
        yield RunFinished(answer=out.response_text, metrics=metrics)

    @staticmethod
    def _cost_total(model: str, usage: UsageAcc) -> float:
        return estimate_cost(model, usage.input_tokens, usage.output_tokens)["total_usd"]
