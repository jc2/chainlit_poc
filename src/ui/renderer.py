"""The consumer side of the contract, for Chainlit.

Maps `AgentEvent` → Chainlit UI. Knows Chainlit, not Pydantic AI. Swap this for
an SSE/React consumer and the agent side stays identical.
"""

from __future__ import annotations

import json
from typing import Any, AsyncIterator, Optional

import chainlit as cl
from chainlit.config import FILES_DIRECTORY

from src.core import (
    AgentEvent,
    AgentStarted,
    Escalation,
    Handoff,
    MilestoneCard,
    PatientIdentified,
    ReasoningDelta,
    ReasoningFinished,
    ReasoningStarted,
    RunFailed,
    RunFinished,
    RunStarted,
    ToolFinished,
    ToolStarted,
    TurnMetrics,
)

ASSISTANT = "Assistant"

# Milestone kind -> the React CustomElement (public/elements/<Name>.jsx) shown inline.
_MILESTONE_ELEMENTS = {
    "patient": "PatientCard",
    "appointment": "AppointmentCardV2",
    "refill": "RefillCardV2",
    "cost": "CostCard",
    "escalation": "EscalationCard",
}


# ---------------------------------------------------------------------------
# Pure helpers (used by app.py; unit-tested without a Chainlit context)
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


def metrics_summary(m: TurnMetrics) -> str:
    """Render the turn's token usage + cost as a compact Markdown block.

    Pure (no Chainlit context) so it stays unit-testable. Shown as a collapsible
    step (like reasoning / tool steps), not as a big card.
    """
    tps = round(m.usage.output_tokens / m.latency_s, 1) if m.latency_s else 0.0
    return (
        f"- **Model**: {m.model}\n"
        f"- **Tokens**: {m.usage.total_tokens} "
        f"(in {m.usage.input_tokens} / out {m.usage.output_tokens} / "
        f"reasoning {m.usage.reasoning_tokens})\n"
        f"- **Cost**: ${m.cost.total_usd:.6f} USD\n"
        f"- **Latency**: {int(m.latency_s * 1000)} ms ({tps} tok/s)\n"
        f"- **Tool calls**: {m.tool_calls}"
    )


def accumulate_usage(totals: dict[str, Any], m: TurnMetrics) -> dict[str, Any]:
    """Fold a turn's metrics into the running session totals (pure)."""
    return {
        "turns": totals.get("turns", 0) + 1,
        "input_tokens": totals.get("input_tokens", 0) + m.usage.input_tokens,
        "output_tokens": totals.get("output_tokens", 0) + m.usage.output_tokens,
        "reasoning_tokens": totals.get("reasoning_tokens", 0) + m.usage.reasoning_tokens,
        "cost_usd": totals.get("cost_usd", 0.0) + m.cost.total_usd,
    }


def session_usage_markdown(totals: dict[str, Any]) -> str:
    inp = totals.get("input_tokens", 0)
    out = totals.get("output_tokens", 0)
    return (
        f"### Session usage\n"
        f"- **Turns**: {totals.get('turns', 0)}\n"
        f"- **Input tokens**: {inp:,}\n"
        f"- **Output tokens**: {out:,}\n"
        f"- **Total tokens**: {inp + out:,}\n"
        f"- **Total cost**: ${totals.get('cost_usd', 0.0):.4f} USD"
    )


def usage_card_props(totals: dict[str, Any]) -> dict[str, Any]:
    """Map session totals to the SessionUsageDonut widget props (pure/testable).

    The pie slices are non-overlapping: input + reasoning + answer, where
    answer = output - reasoning (reasoning is a subset of the output tokens)."""
    inp = int(totals.get("input_tokens", 0))
    out = int(totals.get("output_tokens", 0))
    reasoning = int(totals.get("reasoning_tokens", 0))
    answer = max(out - reasoning, 0)
    return {
        "turns": int(totals.get("turns", 0)),
        "input_tokens": inp,
        "output_tokens": out,
        "reasoning_tokens": reasoning,
        "answer_tokens": answer,
        "total_tokens": inp + out,
        "cost_usd": float(totals.get("cost_usd", 0.0)),
    }


async def update_usage_sidebar(totals: dict[str, Any]) -> None:
    """Render the cumulative session token/cost totals as a rich card in the right
    sidebar (graphical breakdown)."""
    await cl.ElementSidebar.set_title("Usage & cost")
    await cl.ElementSidebar.set_elements(
        [cl.CustomElement(name="SessionUsageDonut", props=usage_card_props(totals))]
    )


async def settings_panel(current: dict[str, Any]) -> None:
    """Agent params exposed in the Chainlit settings panel."""
    from chainlit.input_widget import Select, Slider, Switch

    efforts = ["off", "low", "medium", "high"]
    await cl.ChatSettings(
        [
            Select(
                id="reasoning_effort",
                label="Reasoning effort (extended thinking)",
                values=efforts,
                initial_index=efforts.index(current.get("reasoning_effort", "low")),
            ),
            Slider(
                id="temperature",
                label="Temperature",
                initial=current.get("temperature", 0.7),
                min=0.0,
                max=1.0,
                step=0.1,
            ),
            Switch(
                id="debug",
                label="Debug mode (show internals)",
                initial=current.get("debug", False),
            ),
        ]
    ).send()


# ---------------------------------------------------------------------------
# The per-turn renderer: AgentEvent stream -> Chainlit
# ---------------------------------------------------------------------------
class ChainlitTurnRenderer:
    """Consumes one turn's event stream and renders it. Returns the TurnMetrics
    so the caller can update session state/history."""

    def __init__(self, debug: bool = False) -> None:
        self.debug = debug
        self.answer = cl.Message(content="", author=ASSISTANT)
        self.answer_started = False
        self.thinking_step: Optional[cl.Step] = None
        self.tool_steps: dict[str, cl.Step] = {}
        self.inline_elements: list[cl.Element] = []
        self.metrics: Optional[TurnMetrics] = None
        self.answer_text: str = ""
        # The agent currently acting (set by AgentStarted); used to label the
        # reasoning/tool steps so it's clear WHO is doing each action.
        self.current_agent: str = ""

    def _prefix(self, label: str) -> str:
        return f"{self.current_agent} · {label}" if self.current_agent else label

    async def consume(self, events: AsyncIterator[AgentEvent]) -> Optional[TurnMetrics]:
        async for ev in events:
            await self._handle(ev)
        return self.metrics

    async def _handle(self, ev: AgentEvent) -> None:
        match ev:
            case RunStarted():
                pass

            case AgentStarted(agent=a):
                self.current_agent = a

            case PatientIdentified(patient_id=pid):
                async with cl.Step(type="run", name="Patient identified") as st:
                    st.output = f"Now talking to patient **{pid}**."

            case Handoff(source=src, target=tgt, mode=mode, context=cx, intent=intent):
                title = f"Handoff: {src} -> {tgt}" + (" (resuming)" if mode == "sticky" else "")
                async with cl.Step(type="run", name=title) as st:
                    detail = f"**Mode:** {mode}\n"
                    if intent:
                        detail += f"**Intent:** {intent}\n"
                    detail += f"\n**Context passed to the specialist:**\n```text\n{cx}\n```"
                    st.output = detail

            case Escalation(source=src, reason=rsn, context_summary=cs):
                async with cl.Step(type="run", name=f"Escalation to human ({src})") as st:
                    st.output = f"**Reason:** {rsn}" + (f"\n\n**Context:** {cs}" if cs else "")

            case MilestoneCard(kind=kind, props=p):
                element_name = _MILESTONE_ELEMENTS.get(kind)
                if element_name:
                    self.inline_elements.append(
                        cl.CustomElement(name=element_name, props=p, display="inline")
                    )

            case ReasoningStarted():
                self.thinking_step = cl.Step(type="llm", name=self._prefix("Reasoning"))
                await self.thinking_step.send()

            case ReasoningDelta(delta=d):
                if self.thinking_step is not None:
                    await self.thinking_step.stream_token(d)

            case ReasoningFinished():
                if self.thinking_step is not None:
                    await self.thinking_step.update()
                    self.thinking_step = None

            case ToolStarted(call_id=cid, name=n, args=a, server=s):
                step = cl.Step(type="tool", name=self._prefix(f"{n} — {s}"))
                # Fenced code so the JSON keeps its indentation in the UI (markdown
                # would otherwise collapse the whitespace).
                step.input = f"```json\n{_fmt_args(a)}\n```"
                await step.send()
                self.tool_steps[cid] = step

            case ToolFinished(call_id=cid, result=r, is_error=err):
                step = self.tool_steps.get(cid)
                if step is not None:
                    step.output = f"```json\n{r}\n```"
                    step.is_error = err
                    await step.update()

            case RunFinished(answer=ans, metrics=m):
                self.metrics = m
                self.answer_text = ans or self.answer.content
                if not self.answer_started:
                    self.answer.content = ans or "(no answer)"
                    await self.answer.send()
                if self.inline_elements:
                    self.answer.elements = [*self.inline_elements]
                await self.answer.update()
                # Token usage + cost as a collapsible step (like reasoning/tools),
                # not a big card.
                usage_step = cl.Step(type="tool", name="Tokens & cost")
                usage_step.output = metrics_summary(m)
                await usage_step.send()
                if self.debug:
                    async with cl.Step(type="run", name="Debug - internals") as dbg:
                        dbg.output = (
                            "```json\n"
                            + json.dumps(m.model_dump(), ensure_ascii=False, indent=2)
                            + "\n```"
                        )

            case RunFailed(error=e):
                await cl.Message(content=f"An error occurred: `{e}`", author=ASSISTANT).send()
