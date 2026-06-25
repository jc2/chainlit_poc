"""The consumer side of the contract, for Chainlit.

Given an ``AsyncIterator[AgentEvent]`` (produced by ANY ``AgentRunner``), this
renders it into Chainlit: a reasoning step, streamed answer text, tool steps,
and a UsageCard widget. It also holds the Chainlit-specific UI helpers (model
picker, settings panel, stats sidebar). It knows Chainlit and the contract — it
does NOT import Pydantic AI or any runner. Swap it for a React/SSE consumer and
the agent side stays identical.
"""

from __future__ import annotations

import json
from typing import Any, AsyncIterator, Optional

import chainlit as cl
from chainlit.config import FILES_DIRECTORY

from src.core import (
    AgentEvent,
    ModelInfo,
    ReasoningDelta,
    ReasoningFinished,
    ReasoningStarted,
    RunFailed,
    RunFinished,
    RunStarted,
    TextDelta,
    ToolFinished,
    ToolStarted,
    TurnMetrics,
)

ASSISTANT = "Reasoning Lab"


# ---------------------------------------------------------------------------
# Small UI helpers (used by app.py)
# ---------------------------------------------------------------------------
def ensure_files_dir() -> None:
    """Chainlit persists CustomElement content under `.files/<session>/` using
    mkdir(exist_ok=True) WITHOUT parents=True; if `.files/` is missing at runtime
    that raises and widgets vanish. Recreate it defensively."""
    try:
        FILES_DIRECTORY.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass


def _fmt_args(args: Any) -> str:
    """Pretty-print tool-call arguments for a step's input box."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return args
    try:
        return json.dumps(args, ensure_ascii=False, indent=2)
    except Exception:
        return str(args)


def usage_card_props(m: TurnMetrics) -> dict:
    """Map the agnostic TurnMetrics to the UsageCard widget's props.

    Kept pure (no Chainlit context) so the contract→widget mapping is unit-testable.
    """
    return {
        "model": m.model,
        "input_tokens": m.usage.input_tokens,
        "output_tokens": m.usage.output_tokens,
        "reasoning_tokens": m.usage.reasoning_tokens,
        "text_tokens": m.usage.text_tokens,
        "total_tokens": m.usage.total_tokens,
        "cost_total": m.cost.total_usd,
        "cost_input": m.cost.input_usd,
        "cost_output": m.cost.output_usd,
        "price_input_1m": m.cost.price_input_per_1m,
        "price_output_1m": m.cost.price_output_per_1m,
        "latency_s": m.latency_s,
        "requests": m.requests,
        "tool_calls": m.tool_calls,
    }


def usage_card_element(m: TurnMetrics) -> cl.CustomElement:
    return cl.CustomElement(name="UsageCard", props=usage_card_props(m))


def session_stats_element(stats: dict) -> cl.CustomElement:
    return cl.CustomElement(name="SessionStats", props=dict(stats))


def build_chat_profiles(models: list[ModelInfo]) -> list[cl.ChatProfile]:
    """Build the model picker from whatever models the runner advertises."""
    return [
        cl.ChatProfile(
            name=m.id,
            display_name=m.label,
            markdown_description=m.description,
            default=m.is_default,
        )
        for m in models
    ]


async def settings_panel(current: dict[str, Any]) -> None:
    from chainlit.input_widget import Select, Slider, Switch

    await cl.ChatSettings(
        [
            Select(
                id="reasoning_effort",
                label="🧠 Reasoning effort",
                values=["low", "medium", "high"],
                initial_index=["low", "medium", "high"].index(current["reasoning_effort"]),
            ),
            Slider(
                id="temperature", label="🌡️ Temperature",
                initial=current["temperature"], min=0.0, max=1.0, step=0.1,
            ),
            Switch(id="debug", label="🐞 Debug mode (show internals)", initial=current["debug"]),
        ]
    ).send()


# ---------------------------------------------------------------------------
# The per-turn renderer: AgentEvent stream -> Chainlit
# ---------------------------------------------------------------------------
class ChainlitTurnRenderer:
    """Consumes one turn's event stream and renders it. Returns the TurnMetrics
    so the caller can update cumulative session stats."""

    def __init__(self, debug: bool = False) -> None:
        self.debug = debug
        self.answer = cl.Message(content="", author=ASSISTANT)
        self.answer_started = False
        self.thinking_step: Optional[cl.Step] = None
        self.tool_steps: dict[str, cl.Step] = {}
        self.metrics: Optional[TurnMetrics] = None
        self.answer_text: str = ""  # final answer, for the caller's history

    async def consume(self, events: AsyncIterator[AgentEvent]) -> Optional[TurnMetrics]:
        async for ev in events:
            await self._handle(ev)
        return self.metrics

    async def _start_answer(self) -> None:
        if not self.answer_started:
            await self.answer.send()
            self.answer_started = True

    async def _handle(self, ev: AgentEvent) -> None:
        match ev:
            case RunStarted():
                pass  # could show a placeholder; the steps below are enough

            case ReasoningStarted():
                self.thinking_step = cl.Step(type="llm", name="🧠 Reasoning")
                await self.thinking_step.send()

            case ReasoningDelta(delta=d):
                if self.thinking_step is not None:
                    await self.thinking_step.stream_token(d)

            case ReasoningFinished():
                if self.thinking_step is not None:
                    await self.thinking_step.update()
                    self.thinking_step = None

            case TextDelta(delta=d):
                await self._start_answer()
                await self.answer.stream_token(d)

            case ToolStarted(call_id=cid, name=n, args=a, transport=t):
                suffix = " (MCP)" if t == "mcp" else ""
                step = cl.Step(type="tool", name=f"🔧 {n}{suffix}")
                step.input = _fmt_args(a)
                await step.send()
                self.tool_steps[cid] = step

            case ToolFinished(call_id=cid, result=r, is_error=err):
                step = self.tool_steps.get(cid)
                if step is not None:
                    step.output = r
                    step.is_error = err
                    await step.update()

            case RunFinished(answer=ans, metrics=m):
                self.metrics = m
                self.answer_text = ans or self.answer.content
                if not self.answer_started:
                    self.answer.content = ans or "(no answer)"
                    await self.answer.send()
                self.answer.elements = [usage_card_element(m)]
                await self.answer.update()
                if self.debug:
                    async with cl.Step(type="run", name="🐞 Debug · internals") as dbg:
                        dbg.output = "```json\n" + json.dumps(m.model_dump(), ensure_ascii=False, indent=2) + "\n```"

            case RunFailed(error=e):
                await cl.Message(content=f"⚠️ An error occurred: `{e}`", author=ASSISTANT).send()
