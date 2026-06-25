"""Pydantic AI implementation of AgentRunner.

This is the ONLY place that knows about Pydantic AI's streaming graph
(`agent.iter()`, `ThinkingPartDelta`, `FunctionToolCallEvent`, …). It translates
those provider-specific events into our framework-agnostic ``AgentEvent`` stream.
Swap this file for a LangChainRunner and the UI keeps working unchanged.
"""

from __future__ import annotations

import time
from typing import AsyncIterator

from pydantic_ai import Agent
from pydantic_ai.messages import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    UserPromptPart,
)

from src.agent.pydantic_agent import (
    AVAILABLE_MODELS,
    DEFAULT_MODEL,
    agent,
    build_model_settings,
    get_model,
)
from src.agent.runner import AgentRunner
from src.core import (
    AgentEvent,
    ConversationTurn,
    CostBreakdown,
    ModelInfo,
    ReasoningDelta,
    ReasoningFinished,
    ReasoningStarted,
    RunFailed,
    RunFinished,
    RunStarted,
    TextDelta,
    TokenUsage,
    TurnMetrics,
    RunOptions,
    ToolFinished,
    ToolStarted,
)
from src.agent.pricing import estimate_cost, get_litellm_meta, reset_turn


class PydanticAIRunner(AgentRunner):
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

    @staticmethod
    def _to_pydantic_history(history: list[ConversationTurn]) -> list:
        """Map agnostic turns to Pydantic AI's message objects."""
        messages: list = []
        for turn in history:
            if turn.role == "user":
                messages.append(ModelRequest(parts=[UserPromptPart(content=turn.content)]))
            else:
                messages.append(ModelResponse(parts=[TextPart(content=turn.content)]))
        return messages

    def _build_metrics(self, model: str, usage, elapsed: float, tool_calls: int) -> TurnMetrics:
        details = usage.details or {}
        reasoning_tokens = int(details.get("reasoning_tokens", 0))
        text_tokens = int(details.get("text_tokens", max(usage.output_tokens - reasoning_tokens, 0)))
        c = estimate_cost(model, usage.input_tokens, usage.output_tokens)
        return TurnMetrics(
            model=model,
            usage=TokenUsage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                reasoning_tokens=reasoning_tokens,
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
            requests=getattr(usage, "requests", 1),
            tool_calls=tool_calls,
            provider_meta=get_litellm_meta(),
        )

    async def run(
        self,
        user_message: str,
        history: list[ConversationTurn],
        options: RunOptions,
    ) -> AsyncIterator[AgentEvent]:
        reset_turn()  # fresh provider-metadata bucket
        yield RunStarted(model=options.model)

        pa_history = self._to_pydantic_history(history)
        model = get_model(options.model)
        settings = build_model_settings(options.reasoning_effort, options.temperature)

        start = time.time()
        answer_parts: list[str] = []
        tool_calls = 0

        try:
            async with agent.iter(
                user_message, message_history=pa_history, model=model, model_settings=settings
            ) as run:
                async for node in run:
                    # ---- model is thinking / writing ----
                    if Agent.is_model_request_node(node):
                        reasoning_open = False
                        async with node.stream(run.ctx) as stream:
                            async for event in stream:
                                if isinstance(event, PartStartEvent):
                                    part = event.part
                                    if isinstance(part, ThinkingPart):
                                        yield ReasoningStarted()
                                        reasoning_open = True
                                        if part.content:
                                            yield ReasoningDelta(delta=part.content)
                                    elif isinstance(part, TextPart) and part.content:
                                        answer_parts.append(part.content)
                                        yield TextDelta(delta=part.content)
                                elif isinstance(event, PartDeltaEvent):
                                    delta = event.delta
                                    if isinstance(delta, ThinkingPartDelta) and delta.content_delta:
                                        if not reasoning_open:
                                            yield ReasoningStarted()
                                            reasoning_open = True
                                        yield ReasoningDelta(delta=delta.content_delta)
                                    elif isinstance(delta, TextPartDelta) and delta.content_delta:
                                        answer_parts.append(delta.content_delta)
                                        yield TextDelta(delta=delta.content_delta)
                        if reasoning_open:
                            yield ReasoningFinished()

                    # ---- tools are executing ----
                    elif Agent.is_call_tools_node(node):
                        async with node.stream(run.ctx) as stream:
                            async for event in stream:
                                if isinstance(event, FunctionToolCallEvent):
                                    tool_calls += 1
                                    yield ToolStarted(
                                        call_id=event.part.tool_call_id,
                                        name=event.part.tool_name,
                                        args=event.part.args,
                                    )
                                elif isinstance(event, FunctionToolResultEvent):
                                    tcid = getattr(event, "tool_call_id", None) or getattr(
                                        event.result, "tool_call_id", ""
                                    )
                                    content = getattr(event.result, "content", event.result)
                                    yield ToolFinished(call_id=tcid, result=str(content))
        except Exception as exc:  # noqa: BLE001 - surface as an event, don't crash the stream
            yield RunFailed(error=str(exc))
            return

        elapsed = time.time() - start
        metrics = self._build_metrics(options.model, run.usage, elapsed, tool_calls)
        answer = (run.result.output if run.result else None) or "".join(answer_parts)
        yield RunFinished(answer=answer, metrics=metrics)
